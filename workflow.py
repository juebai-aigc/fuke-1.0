import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experience import recommend, remember, preferences
from executor import _digest, _fingerprint, _save, execute_plan
from production import build_plan
from video import analyze_video


MODULES = ('person', 'scene')


def routes(plan, config, db):
    policies = config.get('modules', {})
    if not isinstance(policies, dict) or policies.keys() - set(MODULES):
        raise ValueError('当前仅支持人物 person 和场景 scene 的素材策略')
    assets = {a['id']: a for a in plan['assets']}
    for task in plan['tasks']:
        for key in task['replace_ids']:
            kind = assets[key]['kind']
            policy = policies.get(kind, {})
            if not isinstance(policy, dict) or policy.keys() - {'experience','record_experience','strategies','force'}:
                raise ValueError(f'{kind} 策略字段错误')
            mode, record = preferences(policy)
            choices = policy.get('strategies', {})
            if not isinstance(choices, dict) or not choices or not all(isinstance(k,str) and k.strip() and isinstance(v,str) and v.strip() for k,v in choices.items()):
                raise ValueError(f'{kind} 需要 strategies，按优先顺序提供版本化策略名及本地素材目录')
            force = policy.get('force')
            if 'force' in policy and force not in choices:
                raise ValueError('指定策略不在当前允许列表内')
            scope = json.dumps(['local-v1',kind,sorted(assets[k]['kind'] for k in task['replace_ids']),sorted(plan['locks']),plan['analysis_size']])
            decision = recommend(task,scope,choices,db,'off' if force else mode,plan.get('analysis_size'))
            strategy = force or decision['selected'] or next(iter(choices))
            if force:
                decision['reason'] = '使用本次明确指定的策略，不检索经验'
            yield dict(decision,shot_id=task['shot_id'],asset_id=key,module=kind,strategy=strategy,
                       directory=choices[strategy],scope=scope,record_experience=record)


def run(config, project, feedback=None):
    source = Path(config['source']).resolve(strict=True)
    project.mkdir(parents=True,exist_ok=True)
    db = project/'experience-v1.sqlite3'
    settings = {k:config.get(k) for k in ('subjects','identity_links','threshold')}
    token = _digest([_fingerprint(source),str(source),settings])
    analysis_file = project/(token+'.json')
    if analysis_file.exists():
        analysis = json.loads(analysis_file.read_text(encoding='utf-8'))
    else:
        analysis = analyze_video(source,config.get('threshold',10),motion=True,visual_check=True,
            subject_seeds=config.get('subjects'),auto_subjects='subjects' not in config,
            identity_links=config.get('identity_links'),relations=True)
        _save(analysis_file,analysis)
    if 'brief' not in config:
        return {'status':'needs_review','stage':'brief','analysis':str(analysis_file)}
    plan = build_plan(analysis,config['brief'])
    work = project/_digest([token,plan])
    work.mkdir(exist_ok=True)
    _save(work/'plan.json',plan)
    if plan['status']!='ready':
        return {'status':'needs_review','stage':'plan','plan':str(work/'plan.json')}
    tasks = {t['shot_id']:t for t in plan['tasks']}
    if feedback is not None:
        digest = feedback['version']
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('版本编号无效')
        version = work/digest
        receipt = json.loads((version/'receipt.json').read_text(encoding='utf-8'))
        if _fingerprint(version/'candidate.mp4')!=receipt['sha256']:
            raise ValueError('候选片指纹不一致')
        sid,kind = feedback['shot_id'],feedback['module']
        matched = [r for r in receipt['routes'] if r['shot_id']==sid and r['module']==kind]
        if not matched or not matched[0]['record_experience']:
            raise ValueError('该镜头模块未授权记录经验')
        if feedback['accepted'] and sid in receipt['repairs']:
            raise ValueError('存在明确返修问题，不能记录为成功')
        r = matched[0]
        kind_config = config.get('modules', {}).get(kind, {})
        recorded = remember(db, kind_config, receipt['sha256'], r['scope'],
                            dict(tasks[sid],shot_id=sid+'@'+kind),r['strategy'],feedback['accepted'],
                            plan.get('analysis_size'))
        return {'status':'recorded' if recorded else 'skipped'}
    decisions = list(routes(plan,config,db))
    _save(work/'routes.json',decisions)
    if not decisions:
        return {'status':'needs_review','stage':'未指定替换，不输出原片副本','plan':str(work/'plan.json')}
    masks = work/'person-masks'
    if any(r['module']=='person' for r in decisions):
        from person_masks import generate
        model = Path(config['model']) if config.get('model') else None
        masks = work/('masks-'+(_fingerprint(model) if model else 'grabcut'))
        if not masks.exists():
            generate(plan,masks,model)
    inputs = {}
    missing = []
    for r in decisions:
        sid,key = r['shot_id'],r['asset_id']
        if not key or Path(key).name!=key or key in ('.','..') or ':' in key:
            raise ValueError('不安全的资产编号')
        task = tasks[sid]
        folder = Path(sid)/key
        base = Path(r['directory'])/folder
        if r['module']=='person':
            asset = next(a for a in plan['assets'] if a['id']==key)
            indices = sorted({s['frame'] for ref in asset['references'] if ref['shot_id']==sid for s in task['paths'][ref['track_id']]})
        else:
            indices = range(task['start_frame'],task['end_frame_exclusive'])
        for i in indices:
            for suffix in ('.png','.mask.png'):
                name = f'{i:08d}{suffix}'
                path = base/name
                if suffix=='.mask.png' and r['module']=='person' and not path.exists():
                    path = masks/folder/name
                if not path.is_file():
                    missing.append(str(base/name))
                else:
                    inputs[str(folder/name)] = (path,_fingerprint(path))
    if missing:
        _save(work/'missing.json',missing)
        return {'status':'needs_review','stage':'layers','missing':str(work/'missing.json'),'routes':decisions}
    digest = _digest([decisions,{k:v[1] for k,v in inputs.items()}])
    version = work/digest
    version.mkdir(exist_ok=True)
    candidate = version/'candidate.mp4'
    state = work/'job.json'
    layers = work/'job.json.layers'
    if not candidate.exists():
        for name,(path,expected) in inputs.items():
            dest = layers/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)/'image'
                stage.write_bytes(path.read_bytes())
                if _fingerprint(stage)!=expected:
                    raise ValueError('素材在导入期间变化')
                stage.replace(dest)
        # 提取结构化条件并保存，供生成适配器和调试使用
        from conditions import extract_conditions, save_conditions
        conditions = extract_conditions(plan, analysis)
        save_conditions(conditions, work/'conditions.json')
        result = execute_plan(plan,candidate,state_path=state,repair_rounds=config.get('repair_rounds',0))
        _save(version/'audit.json',result['audit'])
        _save(version/'receipt.json',{'routes':decisions,'sha256':result['output_sha256'],
             'repairs':[r['shot_id'] for r in result['audit']['repair_tasks']]})
    receipt = json.loads((version/'receipt.json').read_text(encoding='utf-8'))
    if _fingerprint(candidate)!=receipt['sha256']:
        raise ValueError('候选片变化，拒绝复用')
    audit = json.loads((version/'audit.json').read_text(encoding='utf-8'))
    return {'status':audit['status'],'version':digest,'candidate':str(candidate),'audit':str(version/'audit.json'),'routes':decisions}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='本地逐镜制作。配置含 source、subjects、identity_links、brief、modules。路径相对当前工作目录。')
    parser.add_argument('config',type=Path)
    parser.add_argument('--project',required=True,type=Path)
    parser.add_argument('--feedback',type=Path,help='仅记录人工评价，含 version、shot_id、module、accepted')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        feedback = json.loads(args.feedback.read_text(encoding='utf-8-sig')) if args.feedback else None
        if args.feedback and not isinstance(feedback,dict):
            raise ValueError('人工评价应为对象')
        result = run(config,args.project.resolve(),feedback)
        print(json.dumps(result,ensure_ascii=True,indent=2))
        raise SystemExit(int(result['status'] not in ('passed','recorded')))
    except (ValueError,KeyError,TypeError,OSError,ImportError,AttributeError) as exc:
        parser.error(str(exc))
