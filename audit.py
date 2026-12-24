from base64 import b64decode
from math import hypot

from identity import check_saved_profiles, index_tracks, visible_samples
from motion import motion_index
from production import timeline


LIMITS = {'rgb_mae': 8, 'camera_px': 2, 'rotation_deg': 1, 'scale': 0.02, 'center_normalized': 0.04}


def _frames(data, count):
    if data is None:
        return None
    if not isinstance(data, list) or len(data) != count:
        raise ValueError('验收缩略帧数量错误')
    result = []
    for item in data:
        rgb = b64decode(item['rgb'], validate=True)
        if len(rgb) != 432 or type(item['time_ms']) is not int:
            raise ValueError('验收缩略帧格式无效')
        result.append((item['time_ms'], rgb))
    return result


def _centers(path):
    return {s['frame']: (x + w / 2, y + h / 2) for s in path for x, y, w, h in [s['bbox']]}


def _people(candidate):
    if 'identity_profiles' not in candidate:
        return {}
    check_saved_profiles(candidate)
    ranges, tracks = index_tracks(candidate)
    result = {}
    for profile in candidate['identity_profiles']['profiles']:
        for item in profile['tracks']:
            sid = item['shot_id']
            path = tracks[sid, item['track_id']]['samples']
            result.setdefault((sid, profile['identity_id']), []).append(_centers(visible_samples(path, *ranges[sid])))
    return result


def _check_camera(task, plan, candidate, sid, issues, review):
    motion = candidate.get('motion')
    if not motion or motion['analysis_size'] != plan['analysis_size']:
        review.append('缺少同画布运动数据')
        return
    bounds = (task['start_frame'], task['end_frame_exclusive'])
    original = motion_index(task['camera'], bounds)
    actual = motion_index(motion['shots'][sid], bounds)
    for i in range(bounds[0] + 1, bounds[1]):
        a, b = original.get(i, {}), actual.get(i, {})
        if a.get('status') != 'estimated' or b.get('status') != 'estimated':
            if '运动估计缺失或不可靠' not in review:
                review.append('运动估计缺失或不可靠')
            continue
        delta = {'camera_px': hypot(a['center_dx'] - b['center_dx'], a['center_dy'] - b['center_dy']),
                 'scale': abs(a['scale'] - b['scale']),
                 'rotation_deg': abs((a['rotation_deg'] - b['rotation_deg'] + 180) % 360 - 180)}
        if any(value > LIMITS[k] for k, value in delta.items()):
            issues.append({'code': 'camera', 'frame': i, 'delta': delta})


def _locked_pixels(task, assets):
    # 网格与角色框相交时整格视为角色区域，避免把换人引起的边缘变化判成背景变化。
    if task['operation'] == 'preserve':
        return None
    change_scene = any(assets[k]['kind'] == 'scene' for k in task['replace_ids'])
    changed_tracks = {r['track_id'] for k in task['replace_ids'] if assets[k]['kind'] == 'person'
                      for r in assets[k]['references'] if r['shot_id'] == task['shot_id']}
    masks = {}
    for tid, path in task['paths'].items():
        if not change_scene and tid not in changed_tracks:
            continue
        for sample in path:
            x, y, w, h = sample['bbox']
            locked, excluded = masks.setdefault(sample['frame'], (set(), set()))
            for i in range(144):
                col, row = i % 16, i // 16
                if tid in changed_tracks:
                    if col < 16*(x+w) and col+1 > 16*x and row < 9*(y+h) and row+1 > 9*y:
                        excluded.add(i)
                elif col >= 16*x and col+1 <= 16*(x+w) and row >= 9*y and row+1 <= 9*(y+h):
                    locked.add(i)
    return {frame: (locked if change_scene else set(range(144))) - excluded
            for frame, (locked, excluded) in masks.items()}


def audit_plan(plan, candidate):
    ranges = timeline(candidate)
    source, video = plan['source'], candidate['video']
    tasks = plan['tasks']
    if not tasks or candidate['detection']['threshold'] != plan['threshold']:
        raise ValueError('任务为空或切镜阈值不一致')
    expected = _frames(plan['visual_check'], source['frame_count'])
    actual = _frames(candidate.get('visual_check'), video['frame_count'])
    people = _people(candidate)
    assets = {a['id']: a for a in plan['assets']}
    cuts = {cut['frame']: cut['time_ms'] for cut in candidate['cuts']}
    cuts[video['frame_count']] = video['duration_ms']
    cuts[0] = 0
    candidate_ids = {v: k for k, v in ranges.items()}
    shots, repairs = [], []
    prev = (0, 0)
    ids = set()
    for task in tasks:
        sid = task['shot_id']
        start, end = task['start_frame'], task['end_frame_exclusive']
        if (sid in ids or (start, task['start_ms']) != prev or start >= end or task['start_ms'] >= task['end_ms']
                or end > source['frame_count'] or task['operation'] not in ('preserve', 'edit')):
            raise ValueError('任务帧段或操作无效')
        ids.add(sid)
        prev = (end, task['end_ms'])
        issues, review = [], list(task['review'])
        for key in ('width', 'height'):
            if video[key] != source[key]:
                issues.append({'code': key, 'expected': source[key], 'actual': video[key]})
        for frame, ms in [(start, task['start_ms']), (end, task['end_ms'])]:
            if cuts.get(frame) != ms:
                issues.append({'code': 'boundary', 'frame': frame, 'expected_ms': ms, 'actual_ms': cuts.get(frame)})
        for frame in cuts:
            if start < frame < end:
                issues.append({'code': 'unexpected_boundary', 'frame': frame})
        if end == source['frame_count']:
            for key in ('frame_count', 'duration_ms'):
                if video[key] != source[key]:
                    issues.append({'code': key, 'expected': source[key], 'actual': video[key]})
        if task['operation'] == 'edit':
            review.append('人工核对替换结果、互动及未授权区域，不能仅凭时间或运动判定通过')
        masks = _locked_pixels(task, assets)
        if expected is None or actual is None:
            review.append('缺少逐帧时间及画面对照，请使用 --visual-check 分析两片')
        else:
            for i in range(start, min(end, len(actual))):
                (ms, rgb), (new_ms, new_rgb) = expected[i], actual[i]
                if ms != new_ms:
                    issues.append({'code': 'timestamp', 'frame': i, 'expected_ms': ms, 'actual_ms': new_ms})
                cells = range(144) if masks is None else masks.get(i)
                if cells:
                    error = sum(abs(rgb[j] - new_rgb[j]) for cell in cells
                                for j in range(cell * 3, cell * 3 + 3)) / (3 * len(cells))
                    if error > LIMITS['rgb_mae']:
                        if masks is None:
                            issues.append({'code': 'locked_picture', 'frame': i, 'rgb_mae': round(error, 3)})
                        else:
                            review.append(f'第 {i} 帧保护区域颜色偏差 {error:.2f}，需复核主体框边界')
        target = candidate_ids.get((start, end))
        if target and plan['compare_motion']:
            _check_camera(task, plan, candidate, target, issues, review)
        for asset_id in task['asset_ids']:
            asset = assets[asset_id]
            if not target or asset['kind'] != 'person':
                continue
            tids = {r['track_id'] for r in asset['references'] if r['shot_id'] == sid}
            found = people.get((target, asset_id), [])
            if len(tids) != 1 or len(found) != 1:
                review.append(f'{asset_id} 的成片与原片轨道无法一一对应')
                continue
            path = _centers(task['paths'][next(iter(tids))])
            if path.keys() != found[0].keys():
                review.append(f'{asset_id} 的可见帧范围不一致')
            for frame, (x, y) in path.items():
                if frame in found[0]:
                    u, v = found[0][frame]
                    distance = hypot(x - u, y - v)
                    if distance > LIMITS['center_normalized']:
                        issues.append({'code': 'subject_center', 'asset_id': asset_id,
                                       'frame': frame, 'distance': round(distance, 5)})
        status = 'repair' if issues else 'needs_review' if review else 'passed'
        shots.append({'shot_id': sid, 'status': status, 'issues': issues, 'review': review})
        if issues:
            repairs.append({'shot_id': sid, 'start_frame': start, 'end_frame_exclusive': end,
                            'action': 'restore_source' if task['operation'] == 'preserve' else 'redo_edit',
                            'replace_ids': task['replace_ids'], 'reason_codes': sorted({i['code'] for i in issues})})
    if prev != (source['frame_count'], source['duration_ms']):
        raise ValueError('任务未完整覆盖原片')
    status = 'repair' if repairs else 'needs_review' if any(s['review'] for s in shots) else 'passed'
    return {'status': status, 'limits': LIMITS, 'shots': shots, 'repair_tasks': repairs,
            'limitations': '仅验收所列指标。缩略帧差异不能证明细节一致；编辑镜头仍需人工验收。返修沿用原任务锁定条件。'}
