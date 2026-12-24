import base64
import json
import math
import re
import subprocess
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise ValueError(f'{command[0]} 执行失败：{result.stderr.strip()}')
    return result.stdout


def analyze_video(path: Path, threshold: float = 10.0, *, frames_dir: Path | None = None,
                  motion: bool = False, subject_seeds: list | None = None,
                  auto_subjects: bool = False, identity_links: list | None = None,
                  relations: bool = False, visual_check: bool = False) -> dict:
    if not math.isfinite(threshold) or not 0 < threshold <= 100:
        raise ValueError('切镜阈值必须大于 0 且不超过 100')
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError('参考视频必须是本地文件')
    probe = json.loads(_run([
        'ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams', 'V:0',
        '-show_streams', '-show_frames', '-show_entries',
        'stream=width,height,time_base,start_pts,duration_ts:frame=best_effort_timestamp,duration,pkt_duration',
        '-of', 'json', str(path),
    ]))
    frames, streams = probe.get('frames', []), probe.get('streams', [])
    if not streams or not frames:
        raise ValueError('未找到可解码的视频画面')
    stream = streams[0]
    ticks = [frame.get('best_effort_timestamp') for frame in frames]
    if any(type(tick) is not int for tick in ticks) or any(a > b for a, b in zip(ticks, ticks[1:])):
        raise ValueError('视频帧时间戳缺失或乱序，无法锁定镜头时间轴')
    time_base = Fraction(stream['time_base'])
    last = frames[-1]
    duration_ticks = last.get('duration') or last.get('pkt_duration')
    if type(duration_ticks) is int and duration_ticks > 0:
        end_tick = ticks[-1] + duration_ticks
    elif type(stream.get('duration_ts')) is int:
        end_tick = stream.get('start_pts', ticks[0]) + stream['duration_ts']
    else:
        raise ValueError('无法确定最后一帧时长')
    if end_tick <= ticks[-1]:
        raise ValueError('视频结束时间无效')

    marks = _run([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
        '-protocol_whitelist', 'file', '-i', str(path), '-map', '0:V:0',
        '-an', '-sn', '-dn', '-vf',
        f'scdet=t={threshold:.15g},metadata=mode=print:key=lavfi.scd.time:file=-',
        '-fps_mode', 'passthrough', '-f', 'null', '-',
    ])
    cuts = [int(m.group(1)) for m in re.finditer(r'^frame:\s*(\d+)\s+pts:', marks, re.MULTILINE)]
    if any(not 0 <= cut < len(frames) for cut in cuts):
        raise ValueError('切点帧号与视频帧列表不一致')

    boundaries = sorted({0, len(frames), *cuts})
    positions = ticks + [end_tick]
    # 同一个边界只计算一次，两侧镜头使用相同的毫秒值。
    ms = {i: round((positions[i] - ticks[0]) * time_base * 1000) for i in boundaries}
    shots = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        if ms[start] >= ms[end]:
            raise ValueError('相邻切点距离不足一毫秒，无法导入当前排程时间轴')
        shots.append({'id': f'shot_{index:03d}', 'start_ms': ms[start], 'end_ms': ms[end], 'speakers': []})
    result = {
        'video': {'path': str(path), 'width': stream['width'], 'height': stream['height'],
                  'duration_ms': ms[len(frames)], 'frame_count': len(frames),
                  'time_base': str(time_base), 'first_pts': ticks[0]},
        'detection': {'method': 'ffmpeg_scdet', 'threshold': threshold},
        'cuts': [{'frame': i, 'pts': ticks[i], 'time_ms': ms[i]} for i in boundaries[1:-1]],
        'shots': shots,
    }
    if visual_check:
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-protocol_whitelist', 'file',
                              '-i', str(path), '-map', '0:V:0', '-an', '-sn', '-dn', '-vf', 'scale=16:9:flags=area',
                              '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, check=False)
        size = 16 * 9 * 3
        if raw.returncode or len(raw.stdout) != size * len(ticks):
            raise ValueError('验收缩略帧与视频时间轴不一致')
        result['visual_check'] = [
            {'time_ms': round((tick - ticks[0]) * time_base * 1000),
             'rgb': base64.b64encode(raw.stdout[i*size:(i+1)*size]).decode('ascii')}
            for i, tick in enumerate(ticks)]
    if motion or subject_seeds is not None or auto_subjects:
        from motion import analyze_motion
        from subjects import SubjectTracks

        if subject_seeds is not None and auto_subjects:
            raise ValueError('自动检测与人工标注不能同时使用')
        tracks = SubjectTracks(subject_seeds, boundaries, shots) if subject_seeds is not None else None
        detector = None
        if auto_subjects:
            from detect import AutoSubjects

            detector = AutoSubjects(boundaries, shots)
        motion_result = analyze_motion(path, ticks, time_base, boundaries, shots, motion=motion,
                                       tracks=tracks, detector=detector)
        if motion:
            result['motion'] = motion_result
        if tracks is not None:
            result['subject_tracks'] = tracks.result()
        if detector is not None:
            result['subject_tracks'] = detector.result()
    if identity_links is not None:
        from identity import build_identity_profiles

        result['identity_profiles'] = build_identity_profiles(result, identity_links)
    if relations:
        from relations import build_relations

        result['relations'] = build_relations(result)
    if frames_dir is not None:
        frames_dir = frames_dir.resolve()
        if frames_dir.exists():
            raise FileExistsError(f'关键帧输出目录已存在：{frames_dir}')
        keyframes = {}
        for shot, start, end in zip(shots, boundaries, boundaries[1:]):
            midpoint = Fraction(positions[start] + positions[end], 2)
            middle = bisect_right(ticks, midpoint, start, end) - 1
            keyframes[shot['id']] = {
                role: {'frame': i, 'pts': ticks[i],
                       'time_ms': round((ticks[i] - ticks[0]) * time_base * 1000),
                       'file': f'frame_{i:08d}.png'}
                for role, i in [('first', start), ('middle', middle), ('last', end - 1)]
            }
        indexes = sorted({entry['frame'] for shot in keyframes.values() for entry in shot.values()})
        _export_frames(path, frames_dir, indexes)
        result['keyframes'] = {'directory': str(frames_dir), 'shots': keyframes}
    return result


def _export_frames(path: Path, directory: Path, indexes: list[int]) -> None:
    with TemporaryDirectory(dir=directory.parent) as scratch:
        staging = Path(scratch)
        # 通过文件传给 FFmpeg，避免长片的帧选择表达式超出 Windows 命令行长度。
        (staging / 'select.txt').write_text(
            "select='" + '+'.join(f'eq(n,{i})' for i in indexes) + "'", encoding='ascii'
        )
        _run([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
            '-protocol_whitelist', 'file', '-i', str(path), '-map', '0:V:0',
            '-an', '-sn', '-dn', '-/filter:v', 'select.txt', '-fps_mode', 'passthrough',
            '-frames:v', str(len(indexes)), '-c:v', 'png', '-start_number', '0',
            '-f', 'image2', 'selected_%08d.png',
        ], cwd=staging)
        images = sorted(staging.glob('selected_*.png'))
        if len(images) != len(indexes):
            raise ValueError('导出的图片数量与选中的帧数不一致')
        directory.mkdir()
        for image, index in zip(images, indexes):
            image.rename(directory / f'frame_{index:08d}.png')
