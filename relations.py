from itertools import combinations
from math import hypot

from identity import index_tracks, visible_samples


NEAR_GAP = 0.02


def _relation(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = min(ax + aw, bx + bw) - max(ax, bx)
    dy = min(ay + ah, by + bh) - max(ay, by)
    # 边界刚好相接时忽略浮点加法产生的微小正差。
    if dx > 1e-12 and dy > 1e-12:
        return 'overlap', round(dx * dy / min(aw * ah, bw * bh), 10)
    gap = hypot(min(dx, 0), min(dy, 0))
    if gap <= NEAR_GAP + 1e-12:
        return 'near', round(gap, 10)
    return None


def _events(tracks, bounds):
    frames = {}
    for track in tracks:
        previous = -1
        for sample in visible_samples(track.get('samples'), *bounds):
            frame = sample['frame']
            if frame <= previous:
                raise ValueError(f"主体轨道 {track['id']} 存在重复或乱序的可见帧")
            previous = frame
            frames.setdefault(frame, []).append((track['id'], sample))

    events = []
    active = {}
    for frame in sorted(frames):
        current = {}
        for (a, left), (b, right) in combinations(frames[frame], 2):
            relation = _relation(left['bbox'], right['bbox'])
            if relation is None:
                continue
            kind, value = relation
            metric = 'overlap_fraction' if kind == 'overlap' else 'gap'
            event = active.get((a, b))
            if not event or event['kind'] != kind or event['last_frame'] + 1 != frame:
                event = {'track_ids': [a, b], 'kind': kind, 'status': 'needs_review',
                         'start_frame': frame, 'peak_frame': frame, metric: value}
                events.append(event)
            elif (value > event[metric] if kind == 'overlap' else value < event[metric]):
                event.update(peak_frame=frame, **{metric: value})
            event['last_frame'] = frame
            current[a, b] = event
        active = current
    return events


def build_relations(analysis: dict) -> dict:
    ranges, _ = index_tracks(analysis)
    tracks = analysis['subject_tracks']['shots']
    shots = {shot: _events(tracks[shot], bounds) for shot, bounds in ranges.items()}
    return {'method': 'normalized_bbox_pairs', 'near_gap': NEAR_GAP,
            'limitations': '首尾帧均包含。间距按归一化坐标计算，重叠率为交集占较小框的比例。'
                           '二维框不能判断前后遮挡或真实接触；无记录不表示没有互动。',
            'shots': shots}


def build_interactions(analysis, confirmations):
    if not isinstance(confirmations, list):
        raise ValueError('互动确认必须是数组')
    result = build_relations(analysis)
    events = {}
    for sid, items in result['shots'].items():
        bounds = {item['last_frame'] + 1 for item in items if item['kind'] == 'overlap'}
        states = {}
        for track in analysis['subject_tracks']['shots'][sid]:
            for sample in track['samples']:
                if sample['frame'] in bounds:
                    states[track['id'], sample['frame']] = sample['status']
        for event in items:
            a, b = event['track_ids']
            key = (sid, tuple(sorted((a, b))), event['start_frame'], event['last_frame'], event['kind'])
            events[key] = event
            event['candidates'] = ['contact']
            if event['kind'] == 'overlap':
                event['candidates'].append('occlusion')
                frame = event['last_frame'] + 1
                for front, back in ((a, b), (b, a)):
                    if (states.get((back, frame)) == 'lost'
                            and states.get((front, frame)) in ('tracked', 'detected')):
                        event['hint'] = {'possible_front': front, 'lost_track': back, 'frame': frame,
                                         'reason': '重叠后另一轨道丢失，不能据此确认遮挡'}
    fields = {'shot_id', 'track_ids', 'start_frame', 'last_frame', 'kind', 'front_track_id', 'contact'}
    for item in confirmations:
        if not isinstance(item, dict) or item.keys() != fields:
            raise ValueError('互动确认需要镜头、两条轨道、首尾帧、关系类型、前景编号及布尔接触标记')
        ids, front = item['track_ids'], item['front_track_id']
        if (not isinstance(ids, list) or len(ids) != 2 or not all(isinstance(t, str) for t in ids)
                or type(item['start_frame']) is not int or type(item['last_frame']) is not int
                or type(item['contact']) is not bool or (front is not None and
                (item['kind'] != 'overlap' or front not in ids))):
            raise ValueError('互动确认类型、前景轨道或帧范围无效')
        key = (item['shot_id'], tuple(sorted(ids)), item['start_frame'], item['last_frame'], item['kind'])
        event = events.pop(key, None)
        if event is None:
            raise ValueError('互动确认与当前事件不匹配或重复')
        event.update(status='confirmed', front_track_id=front, contact=item['contact'])
    return result
