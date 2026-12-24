import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from production import timeline
from video import analyze_video


def _fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _save(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)/'state'
        stage.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        stage.replace(path)


def _validate(plan, source):
    tasks = plan['tasks']
    if not tasks or plan['status'] != 'ready':
        raise ValueError('需要非空且已确认的计划')
    analysis = analyze_video(source, plan['threshold'], visual_check=bool(plan.get('visual_check')))
    ranges = timeline(analysis)
    if (analysis['video'] != plan['source'] or len(tasks) != len(ranges)
            or analysis.get('visual_check') != plan.get('visual_check')):
        raise ValueError('源视频、画面对照或镜头数量与计划不一致')
    assets = {a['id']: a for a in plan['assets']}
    if len(assets) != len(plan['assets']):
        raise ValueError('资产重复')
    for asset in assets.values():
        if (asset['policy'] not in ('locked','replace') or not asset['references']
                or any(r['shot_id'] not in ranges for r in asset['references'])
                or asset['policy']=='replace' and (asset['kind'] not in ('person','scene') or not asset['target'].strip())):
            raise ValueError('资产授权无效')
    for task, shot in zip(tasks, analysis['shots']):
        sid = shot['id']
        scope = [a for a in assets.values() if any(r['shot_id']==sid for r in a['references'])]
        edits = [a['id'] for a in scope if a['policy']=='replace']
        if (task['shot_id'] != sid or (task['start_frame'], task['end_frame_exclusive']) != ranges[sid]
                or any(task[k] != shot[k] for k in ('start_ms', 'end_ms'))
                or task['status'] != 'ready' or task['review'] or task['replace_ids'] != edits
                or task['asset_ids'] != [a['id'] for a in scope]
                or task['operation'] != ('edit' if edits else 'preserve')):
            raise ValueError(f'{sid} 未通过时间轴、授权或复核检查')
    return assets


def _layers(task, assets, root):
    # 每个编辑镜头使用独立目录，图像编号为全片从零开始的帧号。
    sid = task['shot_id']
    layers = []
    for key in task['replace_ids']:
        asset = assets[key]
        if not key or Path(key).name != key or key in ('.','..') or ':' in key:
            raise ValueError('素材目录要求安全的单段资产编号')
        folder = root/sid/key
        person = asset['kind']=='person'
        tids = {r['track_id'] for r in asset['references'] if r['shot_id']==sid} if person else set()
        if person and not tids:
            raise ValueError('角色缺少轨道')
        boxes = {}
        for tid in tids if person else task['paths']:
            for sample in task['paths'][tid]:
                boxes.setdefault(sample['frame'], []).append(sample['bbox'])
        if person and not boxes:
            raise ValueError('无角色可见证据')
        frames = sorted(boxes) if person else range(task['start_frame'], task['end_frame_exclusive'])
        pairs = {i:(folder/f'{i:08d}.png', folder/f'{i:08d}.mask.png') for i in frames}
        layers.append((person, boxes, pairs))
    return layers


def _blend(frame, i, layers, np, cv2):
    h, w = frame.shape[:2]
    used = np.zeros((h,w),bool)
    for person, boxes, pairs in layers:
        if i not in pairs:
            continue
        image, mask = [cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8), cv2.IMREAD_UNCHANGED) for p in pairs[i]]
        if (image is None or mask is None or image.shape != frame.shape or mask.shape != (h,w)
                or image.dtype != np.uint8 or mask.dtype != np.uint8):
            raise ValueError(f'第 {i} 帧需要原尺寸三通道图和单通道灰度蒙版')
        inside = np.zeros_like(used)
        for x,y,bw,bh in boxes.get(i,[]):
            if not (0<=x<x+bw<=1.000001 and 0<=y<y+bh<=1.000001):
                raise ValueError('轨迹框越界')
            inside[int(y*h):int(np.ceil((y+bh)*h)),int(x*w):int(np.ceil((x+bw)*w))] = True
        active = mask>0
        if not active.any() or (active & (used | (~inside if person else inside))).any():
            raise ValueError(f'第 {i} 帧蒙版为空、重叠或越过保护区')
        used |= active
        alpha = mask.astype(np.uint32)[:,:,None]
        frame = ((frame*(255-alpha)+image[:,:,::-1]*alpha+127)//255).astype(np.uint8)
    return frame


def _render(source, task, layers, dest, av, np, cv2):
    start, end = task['start_frame'], task['end_frame_exclusive']
    with av.open(str(source),options={'protocol_whitelist':'file'}) as reader, dest.open('xb') as stream:
        count = 0
        for i, frame in enumerate(reader.decode(video=0)):
            if i < start:
                continue
            if i >= end:
                break
            stream.write(_blend(frame.to_ndarray(format='rgb24'),i,layers,np,cv2).tobytes())
            count += 1
        if count != end-start:
            raise ValueError('镜头实际解码帧数不符')


def _assemble(plan, clips, dest, times, av, np):
    from fractions import Fraction
    info = plan['source']
    w,h = info['width'],info['height']
    base = Fraction(info['time_base'])
    with av.open(str(dest),'w',format='mp4') as mux:
        video = mux.add_stream('libx264rgb',rate=1/(times[-1]-times[-2]))
        video.width, video.height, video.pix_fmt = w,h,'rgb24'
        video.time_base = video.codec_context.time_base = base
        video.options = {'crf':'0','preset':'ultrafast','bf':'0','tune':'zerolatency'}
        for task,clip in zip(plan['tasks'],clips):
            with clip.open('rb') as stream:
                for i in range(task['start_frame'],task['end_frame_exclusive']):
                    pixels = np.frombuffer(stream.read(w*h*3),np.uint8).reshape(h,w,3)
                    frame = av.VideoFrame.from_ndarray(pixels,format='rgb24')
                    frame.pts,frame.time_base = int(times[i]/base),base
                    for packet in video.encode(frame):
                        mux.mux(packet)
        for packet in video.encode():
            mux.mux(packet)
    with av.open(str(dest)) as reader:
        frames = reader.decode(video=0)
        for clip in clips:
            with clip.open('rb') as stream:
                while raw := stream.read(w*h*3):
                    frame = next(frames,None)
                    if frame is None or raw != frame.to_ndarray(format='rgb24').tobytes():
                        raise ValueError('无损合成回读校验失败')


def _restore_source_clips(source, plan, shot_ids, cache, av, np):
    """对指定镜头用原片帧覆盖缓存，用于 restore_source 返修。"""
    tasks = {t['shot_id']: t for t in plan['tasks']}
    with av.open(str(source), options={'protocol_whitelist': 'file'}) as reader:
        all_frames = list(reader.decode(video=0))
    for sid in shot_ids:
        task = tasks[sid]
        dest = cache / f'{sid}.rgb'
        with dest.open('wb') as stream:
            for i in range(task['start_frame'], task['end_frame_exclusive']):
                stream.write(all_frames[i].to_ndarray(format='rgb24').tobytes())


def _classify_repair(task, repair_entry):
    """根据返修条目判断处理方式。"""
    reason_codes = repair_entry.get('reason_codes', [])
    if 'locked_picture' in reason_codes or 'exact_pts' in reason_codes:
        return 'restore_source'
    if task['operation'] == 'preserve':
        return 'restore_source'
    return 'redo_edit'


def _build_repair_plan(plan, audit_report, max_attempts=3):
    """从验收报告构建返修计划。"""
    repairs = {}
    for entry in audit_report.get('repair_tasks', []):
        sid = entry['shot_id']
        task = next(t for t in plan['tasks'] if t['shot_id'] == sid)
        action = _classify_repair(task, entry)
        repairs[sid] = {
            'action': action,
            'attempts': 0,
            'max_attempts': max_attempts,
            'reason_codes': entry.get('reason_codes', []),
            'task': task,
        }
    return repairs


def execute_plan(plan, output, *, state_path=None, retries=2, repair_rounds=0):
    from regression import clock, inspect
    if type(retries)!=int or not 0<=retries<=10:
        raise ValueError('重试次数应为 0 到 10')
    if type(repair_rounds)!=int or not 0<=repair_rounds<=5:
        raise ValueError('返修轮次应为 0 到 5')
    source = Path(plan['source']['path']).resolve(strict=True)
    output = output.resolve()
    state_path = (state_path or output.with_suffix(output.suffix+'.state.json')).resolve()
    if output.exists() or state_path in (source,output):
        raise FileExistsError('输出已存在或与状态、源文件冲突')
    fingerprint = _fingerprint(source)
    assets = _validate(plan,source)
    edited = any(t['replace_ids'] for t in plan['tasks'])
    if edited:
        if output.suffix.lower()!='.mp4' or not plan.get('visual_check'):
            raise ValueError('编辑需要 --visual-check 分析和 MP4 输出')
        try:
            import av, cv2, numpy as np
        except ImportError as exc:
            raise ValueError('编辑需要 av、opencv-python-headless、numpy') from exc
    elif output.suffix.lower()!=source.suffix.lower():
        raise ValueError('原样保留需要同格式输出')
    times = clock(source)
    state_path.parent.mkdir(parents=True,exist_ok=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    root = state_path.with_name(state_path.name+'.layers')
    cache = state_path.with_name(state_path.name+'.cache')
    signature = _digest([plan,fingerprint,2])
    state = {'version':2,'signature':signature,'source_sha256':fingerprint,'tasks':{}}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('signature')!=signature:
            raise ValueError('计划或原片变化，请使用新状态文件')
    state.update(status='running',output=str(output))
    _save(state_path,state)
    clips = []
    try:
        if edited:
            cache.mkdir(exist_ok=True)
            for task in plan['tasks']:
                sid = task['shot_id']
                record = state['tasks'].setdefault(sid,{'attempts':0})
                dest = cache/(sid+'.rgb')
                clips.append(dest)
                layers = _layers(task,assets,root)
                files = [p for _,_,pairs in layers for pair in pairs.values() for p in pair]
                for attempt in range(retries+1):
                    try:
                        key = _digest([_fingerprint(p) for p in files])
                        if (record.get('status')=='rendered' and record.get('inputs')==key
                                and dest.is_file() and record['sha256']==_fingerprint(dest)):
                            break
                        record.update(status='running',attempts=record['attempts']+1)
                        _save(state_path,state)
                        with TemporaryDirectory(dir=cache) as tmp:
                            stage = Path(tmp)/'shot'
                            _render(source,task,layers,stage,av,np,cv2)
                            if key!=_digest([_fingerprint(p) for p in files]):
                                raise ValueError('处理期间素材变化')
                            stage.replace(dest)
                        record.update(status='rendered',inputs=key,sha256=_fingerprint(dest))
                        record.pop('error',None)
                        _save(state_path,state)
                        break
                    except (OSError,ValueError,cv2.error) as exc:
                        record.update(status='failed',error=str(exc))
                        _save(state_path,state)
                        if isinstance(exc,(FileNotFoundError,ValueError,cv2.error)) or attempt==retries:
                            raise ValueError(f'{sid} 处理失败：{exc}') from exc
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp)/output.name
            if edited:
                _assemble(plan,clips,stage,times,av,np)
            else:
                import shutil
                shutil.copyfile(source,stage)
                if _fingerprint(stage)!=fingerprint:
                    raise ValueError('原片复制校验失败')
                state['tasks'] = {t['shot_id']:{'status':'copied','attempts':1} for t in plan['tasks']}
            if _fingerprint(source)!=fingerprint or clock(stage)!=times:
                raise ValueError('原片变化或合成时间轴不一致')
            report = inspect(plan, analyze_video(stage,plan['threshold'],motion=plan['compare_motion'],visual_check=True))
            for repair in report['repair_tasks']:
                state['tasks'][repair['shot_id']]['status']='repair'
            state.update(audit=report,output_sha256=_fingerprint(stage))
            os.link(stage,output)
    except Exception:
        state['status']='failed'
        _save(state_path,state)
        raise
    state['status']=report['status']
    _save(state_path,state)

    # 局部返修循环：仅对 repair_tasks 中的镜头清除缓存并重渲染
    if repair_rounds>0 and report['status']=='repair':
        repairs = _build_repair_plan(plan, report)
        for round_num in range(repair_rounds):
            redo = [sid for sid,info in repairs.items()
                    if info['action']=='redo_edit' and info['attempts']<info['max_attempts']]
            restore = [sid for sid,info in repairs.items()
                       if info['action']=='restore_source']
            if not redo and not restore:
                break
            # 清除需要重做的缓存
            for sid in redo:
                cache_file = cache/(sid+'.rgb')
                if cache_file.exists():
                    cache_file.unlink()
                repairs[sid]['attempts'] += 1
            # restore_source 镜头：用原片帧覆盖缓存
            if restore:
                _restore_source_clips(source, plan, restore, cache, av, np)
            # 重新组装并验收
            with TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp)/output.name
                _assemble(plan, clips, stage, times, av, np)
                if _fingerprint(source)!=fingerprint or clock(stage)!=times:
                    raise ValueError('返修过程中原片变化或时间轴不一致')
                report = inspect(plan, analyze_video(stage,plan['threshold'],motion=plan['compare_motion'],visual_check=True))
                state.update(audit=report,output_sha256=_fingerprint(stage))
                os.link(stage,output)
            state['status']=report['status']
            _save(state_path,state)
            # 更新返修状态
            for entry in report.get('repair_tasks',[]):
                sid = entry['shot_id']
                if sid in repairs:
                    repairs[sid]['reason_codes'] = entry.get('reason_codes',[])
            if report['status']!='repair':
                break
        state['repair_history'] = {sid:{'action':i['action'],'attempts':i['attempts'],
                                        'status':'resolved' if i['attempts']>0 else 'pending'}
                                   for sid,i in repairs.items()}
        _save(state_path,state)

    return state
