import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

from draft import build_draft
from timeline import Phrase, Shot, plan_dialogue
from video import analyze_video


def check_env() -> int:
    """换机器后确认依赖是否齐全，不读取任何素材。"""
    report = {'python': sys.version.split()[0], 'platform': platform.platform(), 'checks': {}}
    ok = True
    for name in ('ffmpeg', 'ffprobe'):
        found = shutil.which(name)
        report['checks'][name] = {'ok': bool(found), 'path': found}
        ok = ok and bool(found)
    for module in ('cv2', 'numpy'):
        try:
            imported = __import__(module)
            report['checks'][module] = {'ok': True, 'version': getattr(imported, '__version__', '未知')}
        except ImportError:
            report['checks'][module] = {'ok': False, 'version': None}
            ok = False
    report['required'] = 'ffmpeg、ffprobe；动态分析、主体轨道与自动检测额外需要 cv2、numpy'
    report['status'] = 'ready' if ok else 'missing_dependency'
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description='分析本地参考视频，或在锁定的镜头时间轴内规划对白')
    parser.add_argument('input', nargs='?', type=Path, help='对白规划 JSON')
    parser.add_argument('--check-env', action='store_true', help='检查本机依赖，不读取素材')
    parser.add_argument('--analyze-video', type=Path, metavar='视频', help='读取本地视频并检测镜头切点')
    parser.add_argument('--threshold', type=float, metavar='数值', help='切镜阈值，默认 10；越低越灵敏')
    parser.add_argument('--output', type=Path, metavar='JSON', help='将视频分析写入 UTF-8 JSON，不覆盖现有文件')
    parser.add_argument('--frames-dir', type=Path, metavar='目录', help='将各镜头的首、中、尾帧导出为 PNG；目录必须不存在')
    parser.add_argument('--shots-from', type=Path, metavar='JSON', help='对白排程使用视频分析的镜头时间轴')
    parser.add_argument('--draft-from', type=Path, metavar='JSON', help='从含关键帧清单的分析 JSON 生成逐镜头拆解初稿')
    parser.add_argument('--subjects', type=Path, metavar='JSON', help='按标注跟踪主体；数组内每项含 shot_id、id、frame 和归一化 bbox [x,y,w,h]')
    parser.add_argument('--auto-subjects', action='store_true', help='使用 OpenCV 背景差分自动检测主体并建立轨道，需人工复核')
    parser.add_argument('--motion', action='store_true', help='使用 OpenCV 分析每个镜头内的逐帧画面运动')
    parser.add_argument('--vision', action='store_true', help='允许将关键帧发送到配置的视觉接口，仅用于初稿')
    args = parser.parse_args()
    if args.check_env:
        extras = (args.input, args.analyze_video, args.draft_from, args.threshold, args.output,
                  args.frames_dir, args.shots_from, args.subjects)
        if any(value is not None for value in extras) or args.motion or args.auto_subjects or args.vision:
            parser.error('--check-env 不能与其他参数同时使用')
        return check_env()
    if sum(value is not None for value in (args.input, args.analyze_video, args.draft_from)) != 1:
        parser.error('请选择对白规划 JSON、--analyze-video 或 --draft-from，且只能选一项')
    if args.input is None and args.shots_from is not None:
        parser.error('--shots-from 只用于对白排程')
    if args.analyze_video is None and (args.threshold is not None or args.frames_dir is not None
                                       or args.motion or args.subjects is not None or args.auto_subjects):
        parser.error('--threshold、--frames-dir、--motion、--subjects 和 --auto-subjects 只用于视频分析')
    if args.input is not None and args.output is not None:
        parser.error('--output 只用于视频分析或初稿')
    if args.draft_from is None and args.vision:
        parser.error('--vision 只用于初稿')
    try:
        if args.input is None:
            if args.output is not None and args.output.exists():
                raise FileExistsError(f'输出文件已存在：{args.output}')
            if args.draft_from is not None:
                analysis = json.loads(args.draft_from.read_text(encoding='utf-8-sig'))
                result = build_draft(analysis, use_vision=args.vision)
            else:
                seeds = None
                if args.subjects is not None:
                    if args.auto_subjects:
                        raise ValueError('自动检测与人工标注不能同时使用')
                    seeds = json.loads(args.subjects.read_text(encoding='utf-8-sig'))
                    if not isinstance(seeds, list):
                        raise ValueError('主体标注必须是 JSON 数组')
                result = analyze_video(args.analyze_video, 10.0 if args.threshold is None else args.threshold,
                                       frames_dir=args.frames_dir, motion=args.motion, subject_seeds=seeds,
                                       auto_subjects=args.auto_subjects)
            if args.output is None:
                print(json.dumps(result, ensure_ascii=True, indent=2))
            else:
                with args.output.open('x', encoding='utf-8') as output:
                    json.dump(result, output, ensure_ascii=False, indent=2)
                    output.write('\n')
            return 0
        data = json.loads(args.input.read_text(encoding='utf-8-sig'))
        shots = data['shots'] if args.shots_from is None else json.loads(
            args.shots_from.read_text(encoding='utf-8-sig')
        )['shots']
        speakers = data.get('shot_speakers', {})
        known_ids = {shot['id'] for shot in shots}
        if set(speakers) - known_ids:
            raise ValueError('shot_speakers 包含不存在的镜头编号')
        result = plan_dialogue(
            [Shot(**(shot | {'speakers': speakers[shot['id']]} if shot['id'] in speakers else shot))
             for shot in shots],
            data['start_shot'],
            data['speaker'],
            [Phrase(**phrase) for phrase in data['phrases']],
            spill_shots=tuple(data.get('spill_shots', [])),
            start_ms=data.get('start_ms'),
            end_ms=data.get('end_ms'),
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        parser.exit(2, f'输入无效：{exc}\n')
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result['status'] == 'ready' else 1


if __name__ == '__main__':
    raise SystemExit(main())
