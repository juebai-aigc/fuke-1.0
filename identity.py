from copy import deepcopy


def _shot_ranges(analysis):
    shots, cuts, video = (analysis.get(key) for key in ('shots', 'cuts', 'video'))
    if not isinstance(shots, list) or not isinstance(cuts, list) or not isinstance(video, dict):
        raise ValueError('缺少镜头列表、切点或视频帧数，无法校验轨道样本')
    ids = [shot.get('id') if isinstance(shot, dict) else None for shot in shots]
    if any(not isinstance(shot_id, str) or not shot_id.strip() for shot_id in ids) or len(set(ids)) != len(ids):
        raise ValueError('镜头编号无效或重复')
    boundaries = [0, *(cut.get('frame') if isinstance(cut, dict) else None for cut in cuts),
                  video.get('frame_count')]
    if (len(ids) != len(boundaries) - 1 or any(type(frame) is not int for frame in boundaries)
            or any(start >= end for start, end in zip(boundaries, boundaries[1:]))):
        raise ValueError('镜头帧范围无效')
    return {shot_id: (start, end) for shot_id, start, end in zip(ids, boundaries, boundaries[1:])}


def visible_samples(samples, start, end):
    if not isinstance(samples, list):
        return
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        status, frame, box = (sample.get(key) for key in ('status', 'frame', 'bbox'))
        if status not in ('seed', 'tracked', 'detected') or type(frame) is not int or not start <= frame < end:
            continue
        if (not isinstance(box, list) or len(box) != 4
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in box)):
            continue
        x, y, width, height = box
        # 自动框的两个分量分别保留五位小数，边界和最多有 1e-5 的舍入误差。
        limit = 1 + (1e-5 if status == 'detected' else 0) + 1e-12
        if width > 0 and height > 0 and x + width <= limit and y + height <= limit:
            yield sample


def index_tracks(analysis):
    module = analysis.get('subject_tracks')
    if not isinstance(module, dict) or not isinstance(module.get('shots'), dict):
        raise ValueError('分析结果缺少主体轨道模块 subject_tracks.shots')
    shot_tracks = module['shots']
    if any(not isinstance(items, list) for items in shot_tracks.values()):
        raise ValueError('镜头下的主体轨道必须是数组')
    tracks = {}
    ranges = _shot_ranges(analysis)
    if shot_tracks.keys() != ranges.keys():
        raise ValueError('主体轨道与分析结果的镜头编号不一致')
    for shot_id in ranges:
        for track in shot_tracks.get(shot_id, []):
            track_id = track.get('id') if isinstance(track, dict) else None
            if not isinstance(track_id, str) or not track_id.strip():
                raise ValueError(f'{shot_id} 的轨道编号必须是非空字符串')
            key = (shot_id, track_id)
            if key in tracks:
                raise ValueError(f'主体轨道编号重复：{shot_id}/{track_id}')
            tracks[key] = track
    return ranges, tracks


def build_identity_profiles(analysis: dict, links: list) -> dict:
    """仅按人工确认的镜头和轨道编号聚合身份，不推断跨镜头关联。"""
    ranges, tracks = index_tracks(analysis)
    if not isinstance(links, list):
        raise ValueError('人工身份关联必须是数组')
    bindings = {}
    fields = {'identity_id', 'shot_id', 'track_id'}
    for index, link in enumerate(links, start=1):
        if (not isinstance(link, dict) or link.keys() != fields
                or any(not isinstance(value, str) or not value.strip() for value in link.values())):
            raise ValueError(f'第 {index} 项人工关联必须仅含非空字符串 identity_id、shot_id、track_id')
        key = (link['shot_id'], link['track_id'])
        if key not in tracks:
            raise ValueError(f'人工关联引用了不存在的轨道：{key[0]}/{key[1]}')
        if key in bindings:
            raise ValueError(f'轨道不能重复分配身份：{key[0]}/{key[1]}')
        bindings[key] = link['identity_id']

    profiles, pending = {}, []
    for (shot_id, track_id), track in tracks.items():
        reference = deepcopy(next(visible_samples(track.get('samples'), *ranges[shot_id]), None))
        entry = {'shot_id': shot_id, 'track_id': track_id, 'reference': reference}
        identity_id = bindings.get((shot_id, track_id))
        if reference is None:
            pending.append(dict(entry, reason='无有效样本'))
        elif identity_id is None:
            pending.append(dict(entry, reason='未绑定身份'))
        else:
            profiles.setdefault(identity_id, []).append(entry)

    return {'method': 'manual', 'status': 'needs_review' if pending or not tracks else 'ready',
            'profiles': [{'identity_id': identity_id, 'tracks': items} for identity_id, items in profiles.items()],
            'pending': pending}


def check_saved_profiles(analysis):
    saved = analysis['identity_profiles']
    links = [{'identity_id': profile['identity_id'], 'shot_id': item['shot_id'], 'track_id': item['track_id']}
             for profile in saved['profiles'] for item in profile['tracks']]
    if saved != build_identity_profiles(analysis, links):
        raise ValueError('身份档案与当前轨道证据不一致，请用 --identity-links 重新确认')
