from identity import _shot_ranges, check_saved_profiles, index_tracks, visible_samples


def _text(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def build_assets(analysis, assets, replacements):
    ranges = _shot_ranges(analysis)
    tracks = index_tracks(analysis)[1] if 'subject_tracks' in analysis else {}
    catalog = {}
    owners = {}
    if 'identity_profiles' in analysis:
        check_saved_profiles(analysis)
        for profile in analysis['identity_profiles']['profiles']:
            name = profile['identity_id']
            refs = []
            for item in profile['tracks']:
                sid, tid = item['shot_id'], item['track_id']
                owners[sid, tid] = name
                refs.append({'shot_id': sid, 'track_id': tid, 'frame': item['reference']['frame']})
            catalog[name] = {'id': name, 'kind': 'person', 'description': name,
                             'references': refs, 'policy': 'locked'}

    seen, scenes = set(), {}
    for asset in assets:
        if not isinstance(asset, dict) or asset.keys() != {'id', 'kind', 'description', 'references'}:
            raise ValueError('资产需要 id、kind、description、references')
        name, kind, refs = asset['id'], asset['kind'], asset['references']
        if (not _text(name) or name in seen or not _text(asset['description'])
                or kind not in ('person', 'scene', 'costume', 'prop') or not isinstance(refs, list) or not refs):
            raise ValueError('资产编号重复或资产类型、描述、引用无效')
        if (kind == 'person') != (name in catalog):
            raise ValueError('角色编号必须来自已确认身份，其他资产不能占用角色编号')
        seen.add(name)
        record = catalog.setdefault(name, dict(asset, references=[], policy='locked'))
        record['description'] = asset['description']
        fields = {'shot_id', 'frame'} if kind == 'scene' else {'shot_id', 'frame', 'track_id'}
        for ref in refs:
            if not isinstance(ref, dict) or ref.keys() != fields:
                raise ValueError('资产引用需要镜头编号、帧号；非场景资产还需轨道编号')
            sid, frame = ref['shot_id'], ref['frame']
            if sid not in ranges or type(frame) is not int or not ranges[sid][0] <= frame < ranges[sid][1]:
                raise ValueError('资产引用不在镜头范围内')
            if kind == 'scene':
                if scenes.setdefault(sid, name) != name:
                    raise ValueError('同一镜头不能分配多个场景')
            else:
                key = (sid, ref['track_id'])
                if kind == 'person' and owners.get(key) != name:
                    raise ValueError('角色引用不属于该身份')
                if key not in tracks or not any(s['frame'] == frame for s in visible_samples(
                        tracks[key]['samples'], *ranges[sid])):
                    raise ValueError('资产引用缺少可见主体证据')
            if ref not in record['references']:
                record['references'].append(dict(ref))
    for edit in replacements:
        if (not isinstance(edit, dict) or edit.keys() != {'asset_id', 'target'}
                or not _text(edit['asset_id']) or not _text(edit['target'])):
            raise ValueError('替换项只能包含 asset_id 和非空 target 描述')
        record = catalog.get(edit['asset_id'])
        if record is None or record['policy'] != 'locked' or record['kind'] not in ('person', 'scene'):
            raise ValueError('替换资产不存在、重复或不是可替换的角色和场景')
        record.update(policy='replace', target=edit['target'])
    return list(catalog.values())
