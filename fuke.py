import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

from draft import build_draft
from executor import execute_plan
from identity import build_identity_profiles, check_saved_profiles
from relations import build_relations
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
    parser = argparse.ArgumentParser(description='分析参考视频、规划对白、编排逐镜任务或验收成片',
        epilog='任务说明：assets 每项含 id、kind（person/scene/costume/prop）、description、references。'
               '引用含 shot_id、frame，非场景另需 track_id。replacements 每项含 asset_id、target。'
               'confirmations 每项含 shot_id、track_ids、start_frame、last_frame、kind、front_track_id（可为空）、contact（布尔）。'
               '验收返回码：0 指标通过，1 需复核或返修，2 输入错误。')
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
    parser.add_argument('--relations', action='store_true', help='基于主体轨道列出框接近或重叠的待复核帧段，不推断真实接触')
    parser.add_argument('--identities-from', type=Path, metavar='JSON', help='对已有视频分析建立身份档案，不重新解码视频；不传关联表时列出待确认轨道')
    parser.add_argument('--identity-links', type=Path, metavar='JSON', help='人工确认数组，每项含 identity_id、shot_id、track_id；按完整关联表重建档案')
    parser.add_argument('--vision-agents', nargs='+', metavar='别名', help='配合 --vision 指定 2 至 4 个独立模型配置；default 使用原配置，其他别名读取 FUKE_VISION_别名_URL/MODEL/API_KEY')
    parser.add_argument('--vision', action='store_true', help='允许将关键帧发送到配置的视觉接口，仅用于初稿')
    parser.add_argument('--visual-check', action='store_true', help='视频分析时保存逐帧时间和 16×9 RGB 缩略图，供保留镜头验收')
    parser.add_argument('--plan-from', type=Path, metavar='分析JSON', help='生成逐镜任务，默认锁定全部对象；有运动和轨道时分离主体运动')
    parser.add_argument('--brief', type=Path, metavar='JSON', help='配合 --plan-from 提供 assets、replacements、confirmations 数组')
    parser.add_argument('--audit-plan', type=Path, metavar='任务JSON', help='按逐镜任务验收成片，输出差异与局部返修队列')
    parser.add_argument('--execute-plan', type=Path, metavar='任务JSON', help='执行 ready 任务计划，保留任务时间轴并持久化状态')
    parser.add_argument('--execute-output', type=Path, metavar='视频', help='--execute-plan 的输出视频路径')
    parser.add_argument('--execute-state', type=Path, metavar='JSON', help='--execute-plan 的状态文件路径')
    parser.add_argument('--repair-rounds', type=int, metavar='N', default=0, help='--execute-plan 的局部返修轮次，默认 0 不返修')
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument('--candidate-video', type=Path, metavar='视频', help='直接分析本地成片的切点与画面运动')
    candidate.add_argument('--candidate-analysis', type=Path, metavar='分析JSON', help='使用已有成片分析，可包含人工确认的角色轨道')
    args = parser.parse_args()
    if args.visual_check and not args.analyze_video:
        parser.error('--visual-check 只能与 --analyze-video 搭配使用')
    if args.check_env:
        extras = (args.input, args.analyze_video, args.draft_from, args.threshold, args.output,
                  args.frames_dir, args.shots_from, args.subjects, args.identities_from,
                  args.identity_links, args.vision_agents, args.plan_from, args.brief, args.audit_plan,
                  args.execute_plan, args.execute_output, args.execute_state, args.candidate_video,
                  args.candidate_analysis) or args.repair_rounds
        if any(value is not None for value in extras) or args.motion or args.auto_subjects or args.vision or args.relations:
            parser.error('--check-env 不能与其他参数同时使用')
        return check_env()
    modes = (args.input, args.analyze_video, args.draft_from, args.identities_from, args.plan_from, args.audit_plan, args.execute_plan)
    if sum(value is not None for value in modes) != 1:
        parser.error('对白规划、视频分析、初稿、身份档案、任务编排、执行和成片验收必须且只能选一项')
    if args.execute_plan and not args.execute_output:
        parser.error('--execute-plan 必须搭配 --execute-output')
    if args.execute_output and not args.execute_plan:
        parser.error('--execute-output 只能与 --execute-plan 一起使用')
    if args.brief and not args.plan_from:
        parser.error('--brief 只能与 --plan-from 一起使用')
    if bool(args.audit_plan) != bool(args.candidate_video or args.candidate_analysis):
        parser.error('--audit-plan 需搭配 --candidate-video 或 --candidate-analysis')
    if args.audit_plan and (args.identity_links or args.relations):
        parser.error('验收前请在成片分析中完成身份确认，不可在验收时变更任务')
    if args.identity_links is not None or args.relations:
        if args.input is not None:
            parser.error('--identity-links 和 --relations 不能用于对白排程')
        if args.analyze_video is not None and args.subjects is None and not args.auto_subjects:
            parser.error('分析视频时身份关联或空间关系需要 --subjects 或 --auto-subjects')
    if args.vision_agents is not None and not args.vision:
        parser.error('--vision-agents 需要显式指定 --vision 才能发送关键帧')
    if args.input is None and args.shots_from is not None:
        parser.error('--shots-from 只用于对白排程')
    if args.analyze_video is None and (args.threshold is not None or args.frames_dir is not None
                                       or args.motion or args.subjects is not None or args.auto_subjects):
        parser.error('--threshold、--frames-dir、--motion、--subjects 和 --auto-subjects 只用于视频分析')
    if args.input is not None and args.output is not None:
        parser.error('--output 不用于对白排程')
    if args.draft_from is None and args.vision:
        parser.error('--vision 只用于初稿')
    try:
        if args.input is None:
            if args.output is not None and args.output.exists():
                raise FileExistsError(f'输出文件已存在：{args.output}')
            links = None
            if args.identity_links is not None:
                links = json.loads(args.identity_links.read_text(encoding='utf-8-sig'))
                if not isinstance(links, list):
                    raise ValueError('身份关联表必须是 JSON 数组')
            source = args.draft_from or args.identities_from or args.plan_from
            if args.audit_plan:
                from audit import audit_plan

                plan = json.loads(args.audit_plan.read_text(encoding='utf-8-sig'))
                if args.candidate_video:
                    analysis = analyze_video(args.candidate_video, plan['threshold'], motion=plan['compare_motion'],
                                             visual_check=bool(plan['visual_check']))
                else:
                    analysis = json.loads(args.candidate_analysis.read_text(encoding='utf-8-sig'))
                result = audit_plan(plan, analysis)
            elif args.execute_plan:
                plan = json.loads(args.execute_plan.read_text(encoding='utf-8-sig'))
                result = execute_plan(plan, args.execute_output, state_path=args.execute_state,
                                      repair_rounds=args.repair_rounds)
            elif source is not None:
                result = json.loads(source.read_text(encoding='utf-8-sig'))
                if links is not None or (args.identities_from and 'identity_profiles' not in result):
                    result['identity_profiles'] = build_identity_profiles(result, links or [])
                elif not args.plan_from and 'identity_profiles' in result:
                    check_saved_profiles(result)
                if args.plan_from:
                    from production import build_plan

                    brief = json.loads(args.brief.read_text(encoding='utf-8-sig')) if args.brief else {}
                    result = build_plan(result, brief)
                elif args.relations or 'relations' in result:
                    result['relations'] = build_relations(result)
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
                                       auto_subjects=args.auto_subjects, identity_links=links,
                                       relations=args.relations, visual_check=args.visual_check)
            if args.draft_from is not None:
                result = build_draft(result, use_vision=args.vision, vision_agents=args.vision_agents)
            if args.output is None:
                print(json.dumps(result, ensure_ascii=True, indent=2))
            else:
                with args.output.open('x', encoding='utf-8') as output:
                    json.dump(result, output, ensure_ascii=False, indent=2)
                    output.write('\n')
            return int(bool(args.audit_plan and result['status'] != 'passed'))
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
