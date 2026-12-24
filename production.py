from copy import deepcopy

from assets import build_assets
from identity import _shot_ranges, visible_samples
from motion import build_subject_motion, motion_index
from relations import build_interactions


def timeline(analysis):
    ranges = _shot_ranges(analysis)
    video = analysis['video']
    if any(type(video[k]) is not int or video[k] <= 0 for k in ('duration_ms', 'width', 'height')):
        raise ValueError('视频时长或画面尺寸无效')
    times = [0, *(cut['time_ms'] for cut in analysis['cuts']), video['duration_ms']]
    for shot, start, end in zip(analysis['shots'], times, times[1:]):
        if (type(end) is not int or start >= end or (shot['start_ms'], shot['end_ms']) != (start, end)):
            raise ValueError('镜头时间轴与切点或视频时长不一致')
    if not 0 < analysis['detection']['threshold'] <= 100:
        raise ValueError('切镜阈值无效')
    return ranges


def build_plan(analysis, brief):
    if (not isinstance(brief, dict) or brief.keys() - {'assets', 'replacements', 'confirmations'}
            or not all(isinstance(v, list) for v in brief.values())):
        raise ValueError('任务说明只接受 assets、replacements、confirmations 三个数组')
    ranges = timeline(analysis)
    catalog = build_assets(analysis, brief.get('assets', []), brief.get('replacements', []))
    confirmations = brief.get('confirmations', [])
    has_tracks = 'subject_tracks' in analysis
    motion = analysis.get('motion')
    interactions = build_interactions(analysis, confirmations) if has_tracks or confirmations else None
    residual = build_subject_motion(analysis) if has_tracks and motion else None
    tasks = []
    for shot in analysis['shots']:
        sid = shot['id']
        start, end = ranges[sid]
        scoped = [a for a in catalog if any(r['shot_id'] == sid for r in a['references'])]
        edits = [a for a in scoped if a['policy'] == 'replace']
        events = interactions['shots'][sid] if interactions else []
        camera = motion['shots'][sid] if motion else []
        if motion and not residual:
            motion_index(camera, (start, end))
        tracks = analysis.get('subject_tracks', {}).get('shots', {}).get(sid, [])
        paths = {t['id']: [{'frame': s['frame'], 'bbox': s['bbox'].copy()}
                            for s in visible_samples(t['samples'], start, end)] for t in tracks}
        review = []
        if edits:
            if any(e['status'] != 'confirmed' for e in events):
                review.append('互动尚未确认')
            if not motion or len(camera) != end - start or any(m['status'] == 'unreliable' for m in camera):
                review.append('运镜证据不完整')
            if not paths:
                review.append('没有主体轨道，需核对前景保护范围')
            if (any(s['status'] == 'lost' for t in tracks for s in t['samples'])
                    or any(not path or any(b['frame'] != a['frame'] + 1 for a, b in zip(path, path[1:]))
                           for path in paths.values())):
                review.append('轨道丢失或不连续，禁止补猜主体位置')
            assigned = {r['track_id'] for a in scoped if a['kind'] in ('person', 'prop')
                        for r in a['references'] if r['shot_id'] == sid}
            if paths.keys() - assigned:
                review.append('未分配的主体轨道仍锁定，需确认其归属')
        tasks.append({'shot_id': sid, 'start_frame': start, 'end_frame_exclusive': end,
                      'start_ms': shot['start_ms'], 'end_ms': shot['end_ms'],
                      'operation': 'edit' if edits else 'preserve',
                      'asset_ids': [a['id'] for a in scoped], 'replace_ids': [a['id'] for a in edits],
                      'status': 'needs_review' if review else 'ready', 'review': review,
                      'keyframes': deepcopy(analysis.get('keyframes', {}).get('shots', {}).get(sid, {})),
                      'camera': [entry.copy() for entry in camera], 'paths': paths, 'interactions': events,
                      'subject_motion': residual['shots'][sid] if residual else []})
    return {'status': 'needs_review' if any(t['review'] for t in tasks) else 'ready',
            'source': analysis['video'].copy(), 'threshold': analysis['detection']['threshold'],
            'locks': ['timeline', 'composition', 'camera', 'action', 'interactions', 'lighting', 'color',
                      'costume', 'prop', 'all_unlisted_objects'],
            'compare_motion': bool(motion), 'analysis_size': list(motion['analysis_size']) if motion else None,
            'motion_limits': residual['limitations'] if residual else None,
            'interaction_limits': interactions['limitations'] if interactions else None,
            'keyframe_directory': analysis.get('keyframes', {}).get('directory'),
            'visual_check': deepcopy(analysis.get('visual_check')), 'assets': catalog, 'tasks': tasks}
