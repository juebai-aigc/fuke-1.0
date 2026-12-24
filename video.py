import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path


def _run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise ValueError(f'{command[0]} 执行失败：{result.stderr.strip()}')
    return result.stdout


def analyze_video(path: Path, threshold: float = 10.0) -> dict:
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
    return {
        'video': {'path': str(path), 'width': stream['width'], 'height': stream['height'],
                  'duration_ms': ms[len(frames)], 'frame_count': len(frames),
                  'time_base': str(time_base), 'first_pts': ticks[0]},
        'detection': {'method': 'ffmpeg_scdet', 'threshold': threshold},
        'cuts': [{'frame': i, 'pts': ticks[i], 'time_ms': ms[i]} for i in boundaries[1:-1]],
        'shots': shots,
    }
