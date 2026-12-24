import argparse
import json
import sqlite3
from contextlib import closing
from math import hypot, isfinite
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='按项目选择经验检索和人工反馈；只输出路由决策，不调用模型')
    parser.add_argument('plan',type=Path)
    parser.add_argument('--project',type=Path,required=True,help='同一项目使用独立目录')
    parser.add_argument('--experience',choices=['off','suggest','auto'],default='off')
    parser.add_argument('--strategy',action='append',required=True,help='当前允许的策略别名及版本，可重复；首项为默认值')
    parser.add_argument('--record-experience',action='store_true',help='仅记录本次显式提交的人工反馈')
    parser.add_argument('--feedback',type=Path,help='反馈 JSON，含 shot_id、strategy、accepted、candidate_sha256')
    args = parser.parse_args()
    try:
        if args.record_experience != bool(args.feedback):
            raise ValueError('反馈文件和记录授权必须同时提供')
        if any(not s.strip() for s in args.strategy):
            raise ValueError('策略名不能为空')
        plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
        assets = {a['id']:a['kind'] for a in plan['assets']}
        db = args.project/'experience-v1.sqlite3'
        mode, record = preferences(vars(args))
        feedback = json.loads(args.feedback.read_text(encoding='utf-8-sig')) if record else None
        output = {'experience':mode, 'recorded':False, 'routes':[]}
        pending = None
        for task in plan['tasks']:
            if task['operation']!='edit':
                continue
            sid = task['shot_id']
            scope = json.dumps([sorted(assets[k] for k in task['replace_ids']),sorted(plan['locks']),plan['analysis_size']])
            if plan['status']!='ready' or task['status']!='ready' or task['review']:
                output['routes'].append({'shot_id':sid,'status':'needs_review'})
                continue
            route = recommend(task,scope,args.strategy,db,mode,plan.get('analysis_size'))
            route.update(shot_id=sid, strategy=route['selected'] or args.strategy[0])
            output['routes'].append(route)
            if record and feedback['shot_id']==sid:
                import re
                run = feedback['candidate_sha256']
                if not re.fullmatch('[0-9a-f]{64}',run) or feedback['strategy'] not in args.strategy or pending:
                    raise ValueError('成片指纹、策略或镜头编号无效')
                pending = (run,scope,task,feedback['strategy'],feedback['accepted'])
        if record:
            if not pending:
                raise ValueError('反馈不对应可执行编辑镜头')
            args.project.mkdir(parents=True,exist_ok=True)
            output['recorded'] = remember(db,vars(args),*pending,plan.get('analysis_size'))
        print(json.dumps(output,indent=2,ensure_ascii=False))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,sqlite3.Error) as exc:
        parser.error(str(exc))


def preferences(request):
    mode = request.get('experience', 'off')
    record = request.get('record_experience', False)
    if mode not in ('off', 'suggest', 'auto') or type(record) is not bool:
        raise ValueError('experience 只能为 off、suggest、auto；record_experience 必须是布尔值')
    return mode, record


def features(task, analysis_size=None):
    frames = task['end_frame_exclusive'] - task['start_frame']
    motion = [m for m in task['camera'] if m['status'] == 'estimated']
    if frames < 2 or len(motion) != frames - 1:
        return None
    # center_dx/dy 是分析画布像素位移，归一化到画布尺寸
    w, h = analysis_size or [320, 180]
    scale = max(w, h)
    speed = sum(hypot(m['center_dx'], m['center_dy']) for m in motion)/len(motion)/scale
    boxes = [s['bbox'] for path in task['paths'].values() for s in path]
    area = sum(w*h for x,y,w,h in boxes)/frames
    return [min(1, (task['end_ms']-task['start_ms'])/10000), min(1, speed*10),
            min(1, len(task['paths'])/5), min(1, area), float(bool(task['interactions']))]


def recommend(task, scope, allowed, database, mode, analysis_size=None):
    if mode not in ('off','suggest','auto'):
        raise ValueError('无效经验模式')
    result = {'mode': mode, 'recommendation': None, 'selected': None}
    if mode == 'off':
        return result | {'reason': '未授权检索'}
    vector = features(task, analysis_size)
    if vector is None or task['review'] or not allowed:
        return result | {'reason': '缺少可靠运动、复核或可用策略'}
    path = Path(database).resolve()
    if not path.is_file():
        return result | {'reason': '无历史记录'}
    from contextlib import closing
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT run, strategy, vector, accepted FROM observations WHERE scope=?', (scope,))
        matches = {}
        for run, strategy, raw, accepted in rows:
            if strategy not in allowed:
                continue
            other = json.loads(raw)
            if len(other) != len(vector) or not all(isfinite(x) and 0<=x<=1 for x in other):
                continue
            distance = hypot(*(a-b for a,b in zip(vector, other))) / len(vector)**0.5
            if distance <= 0.15:
                bucket = matches.setdefault(strategy, {})
                bucket[run] = min(bucket.get(run, 1), accepted)
    ranked = sorted(((sum(r.values())/len(r), len(r), s) for s,r in matches.items()), reverse=True)
    if not ranked or ranked[0][0] < 0.8 or (len(ranked)>1 and ranked[0][0]==ranked[1][0]):
        return result | {'reason': '无明确匹配或历史评价冲突'}
    rate, count, best = ranked[0]
    result.update(recommendation=best, matched_runs=count, acceptance_rate=rate)
    if mode=='auto' and count>=3 and rate==1:
        result.update(selected=best, reason='相似任务至少三次独立运行均获人工认可')
    else:
        result['reason']='仅供参考，未自动采用'
    return result


def remember(database, request, run, scope, task, strategy, accepted, analysis_size=None):
    if not preferences(request)[1]:
        return False
    vector = features(task, analysis_size)
    if type(accepted) is not bool or vector is None or task['review'] or not run or not strategy:
        raise ValueError('记录经验需要有效运行、策略、人工评价和可靠镜头证据')
    from contextlib import closing
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS observations (run TEXT, shot TEXT, scope TEXT, strategy TEXT, vector TEXT, accepted INTEGER, PRIMARY KEY(run,shot))')
        db.execute('INSERT OR REPLACE INTO observations VALUES (?,?,?,?,?,?)',
                   (run,task['shot_id'],scope,strategy,json.dumps(vector,allow_nan=False),int(accepted)))
    return True


if __name__ == '__main__':
    main()
