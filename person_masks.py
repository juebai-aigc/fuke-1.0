import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from executor import _validate, _fingerprint
from regression import clock


def segment(image, boxes, net=None):
    h, w = image.shape[:2]
    if net is not None:
        # OpenCV Zoo PP-HumanSeg 2023mar，输出为背景和人物两类概率。
        blob = cv2.dnn.blobFromImage(image, 1/127.5, (192, 192), (127.5,)*3, swapRB=True)
        net.setInput(blob)
        scores = net.forward()
        if scores.shape != (1, 2, 192, 192) or not np.isfinite(scores).all():
            raise ValueError('需要 PP-HumanSeg 2023mar 双通道模型')
        margin = cv2.resize(scores[0,1]-scores[0,0], (w,h))
    results = {}
    for tid, (x,y,bw,bh) in boxes.items():
        if not (0<=x<x+bw<=1.000001 and 0<=y<y+bh<=1.000001):
            raise ValueError('无效主体框')
        left,top = int(w*x),int(h*y)
        right,bottom = min(w,int(np.ceil(w*(x+bw)))),min(h,int(np.ceil(h*(y+bh))))
        roi = np.s_[top:bottom,left:right]
        result = np.zeros((h,w), np.uint8)
        if net is not None:
            result[roi] = (margin[roi]>0).astype(np.uint8)*255
        elif min(right-left,bottom-top)>=5 and (right-left)*(bottom-top)<h*w:
            labels = np.zeros_like(result)
            cv2.grabCut(image,labels,(left,top,right-left,bottom-top),None,None,5,cv2.GC_INIT_WITH_RECT)
            result[roi] = (labels[roi]&1)*255
        area = np.count_nonzero(result)
        if 0.01*result[roi].size <= area < 0.99*result[roi].size:
            results[tid] = result
    return results


def generate(plan, root, model=None):
    source = Path(plan['source']['path']).resolve(strict=True)
    assets = _validate(plan, source)
    tasks = plan['tasks']
    owners = {}
    for task in tasks:
        sid = task['shot_id']
        for key in task['replace_ids']:
            asset = assets[key]
            if asset['kind']!='person':
                continue
            if not key or key in ('.','..') or Path(key).name!=key or ':' in key:
                raise ValueError('角色编号不适合作为目录名')
            for ref in asset['references']:
                if ref['shot_id']==sid:
                    tid = ref['track_id']
                    if owners.setdefault((sid,tid),key)!=key or not task['paths'][tid]:
                        raise ValueError('身份冲突或缺少可见轨迹')
    if not owners:
        raise ValueError('计划中没有待替换的已确认角色')
    net = cv2.dnn.readNetFromONNX(str(model)) if model else None
    times = clock(source)
    report = {'method':'pp-humanseg' if model else 'grabcut', 'source_sha256':_fingerprint(source),
              'model_sha256':_fingerprint(model) if model else None,'written':0,'missing':[],
              'status':'needs_review','review':'抽查人物轮廓、衣物及遮挡；GrabCut 仅区分框内前景，不识别身份。'}
    root = root.resolve()
    if root.exists():
        raise FileExistsError('请指定新的蒙版目录')
    root.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp, av.open(str(source),options={'protocol_whitelist':'file'}) as reader:
        stage = Path(tmp)/'layers'
        stage.mkdir()
        frames = reader.decode(video=0)
        for task in tasks:
            sid = task['shot_id']
            visible = {}
            for tid,path in task['paths'].items():
                for sample in path:
                    i = sample['frame']
                    if not task['start_frame']<=i<task['end_frame_exclusive'] or tid in visible.setdefault(i,{}):
                        raise ValueError('轨道帧越界或重复')
                    visible[i][tid] = sample['bbox']
            for i in range(task['start_frame'],task['end_frame_exclusive']):
                frame = next(frames,None)
                if frame is None or frame.pts is None or frame.pts*frame.time_base-times[i]!=plan['source']['first_pts']*frame.time_base:
                    raise ValueError('解码帧与时间轴不匹配')
                boxes = visible.get(i,{})
                targets = {tid:owners[sid,tid] for tid in boxes if (sid,tid) in owners}
                if not targets:
                    continue
                image = frame.to_ndarray(format='bgr24')
                h,w = image.shape[:2]
                if (w,h)!=(plan['source']['width'],plan['source']['height']):
                    raise ValueError('画布尺寸变化')
                safe = {}
                for tid,key in targets.items():
                    x,y,bw,bh = boxes[tid]
                    overlap = any(other!=tid and min(x+bw,u+uw)>max(x,u) and min(y+bh,v+vh)>max(y,v)
                                  for other,(u,v,uw,vh) in boxes.items())
                    if not overlap:
                        safe[tid] = boxes[tid]
                masks = segment(image,safe,net) if safe else {}
                for key in sorted(set(targets.values())):
                    ids = [tid for tid in targets if targets[tid]==key]
                    if any(tid not in masks for tid in ids):
                        report['missing'].append({'shot_id':sid,'asset_id':key,'frame':i,
                            'reason':'主体框重叠' if any(tid not in safe for tid in ids) else '前景证据不足'})
                        continue
                    folder = stage/sid/key
                    folder.mkdir(parents=True,exist_ok=True)
                    ok,png = cv2.imencode('.png',np.maximum.reduce([masks[t] for t in ids]))
                    if not ok:
                        raise ValueError('蒙版编码失败')
                    (folder/f'{i:08d}.mask.png').write_bytes(png.tobytes())
                    report['written'] += 1
        if next(frames,None) is not None or _fingerprint(source)!=report['source_sha256']:
            raise ValueError('源视频发生变化或存在额外帧')
        (stage/'masks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        stage.rename(root)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='按已确认的人物替换计划生成逐帧灰度蒙版，白色可编辑。输出到新目录，例如 job.json.layers；执行时指定 --execute-state job.json。')
    parser.add_argument('plan',type=Path)
    parser.add_argument('--layers',required=True,type=Path)
    parser.add_argument('--model',type=Path,help='本地 OpenCV Zoo human_segmentation_pphumanseg_2023mar.onnx；省略时使用轨道引导 GrabCut 前景候选')
    args = parser.parse_args()
    try:
        result = generate(json.loads(args.plan.read_text(encoding='utf-8-sig')),args.layers,args.model)
    except (OSError,ValueError,KeyError,IndexError,TypeError,cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=True,indent=2))
    raise SystemExit(int(bool(result['missing'])))
