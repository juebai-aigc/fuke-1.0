import argparse
import json
from fractions import Fraction
from math import fsum, hypot, isfinite, sqrt
from pathlib import Path
from statistics import median

from audit import _centers, _people, audit_plan
from motion import motion_index
from production import timeline
from video import _run, analyze_video


def fit(points, tolerance):
    # 每行是原片帧号、相对时间（秒）、待测值。仅诊断，不修改轨迹。
    rows = list(points)
    if not rows:
        return {'status': 'insufficient', 'n': 0}
    frames, x, y = zip(*rows)
    if (not all(isfinite(v) for v in (*x, *y, tolerance)) or tolerance < 0
            or any(a >= b for a, b in zip(frames, frames[1:]))
            or any(a > b for a, b in zip(x, x[1:]))):
        raise ValueError('拟合样本无效或乱序')
    n = len(rows)
    result = {'n': n, 'first_frame': frames[0], 'last_frame': frames[-1],
              'mae_from_zero': fsum(map(abs, y))/n, 'rmse_from_zero': sqrt(fsum(v*v for v in y)/n),
              'over_limit_frames': [i for i, _, v in rows if abs(v) > tolerance]}
    mx, my = fsum(x)/n, fsum(y)/n
    xx = fsum((t-mx)**2 for t in x)
    if n < 3 or not xx:
        return result | {'status': 'insufficient'}
    slope = fsum((t-mx)*(v-my) for _, t, v in rows)/xx
    residual = [(v-my)-slope*(t-mx) for _, t, v in rows]
    sse = fsum(r*r for r in residual)
    sst = fsum((v-my)**2 for v in y)
    mid = median(residual)
    cutoff = max(tolerance, 1e-10, 3.5*1.4826*median(abs(r-mid) for r in residual))
    return result | {'status': 'estimated', 'slope_per_second': slope, 'intercept': my-slope*mx,
                     'r2': None if min(y) == max(y) or not sst else 1-sse/sst,
                     'residual_mae': fsum(map(abs, residual))/n, 'residual_rmse': sqrt(sse/n),
                     'residuals': [{'frame': i, 'value': r} for i, r in zip(frames, residual)],
                     'outlier_frames': [i for i, r in zip(frames, residual) if abs(r-mid) > cutoff]}


def clock(path):
    probe = json.loads(_run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams',
        'V:0', '-show_frames', '-show_streams', '-show_entries',
        'stream=time_base,start_pts,duration_ts:frame=best_effort_timestamp,duration,pkt_duration',
        '-of', 'json', str(Path(path).resolve(strict=True))]))
    stream, frames = probe['streams'][0], probe['frames']
    ticks = [f['best_effort_timestamp'] for f in frames]
    duration = frames[-1].get('duration') or frames[-1].get('pkt_duration')
    end = ticks[-1]+duration if duration and duration > 0 else stream.get('start_pts', ticks[0])+stream['duration_ts']
    ticks.append(end)
    base = Fraction(stream['time_base'])
    if base <= 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError('时间戳不严格递增')
    return [(t-ticks[0])*base for t in ticks]


def segments(rows, limit):
    groups = []
    for row in rows:
        if not groups or groups[-1][-1][0]+1 != row[0] or len(groups[-1]) == 30:
            groups.append([])
        groups[-1].append(row)
    return [fit(group, limit) for group in groups]


def inspect(plan, candidate):
    report = audit_plan(plan, candidate)
    a, b = clock(plan['source']['path']), clock(candidate['video']['path'])
    if len(a)-1 != plan['source']['frame_count'] or len(b)-1 != candidate['video']['frame_count']:
        raise ValueError('视频与分析帧数不符')
    if len(a) != len(b):
        report['regression'] = {'status': '帧数不一致，禁止按序号拟合'}
        return report
    drift = [(i, float(t), float((u-t)*1000)) for i, (t, u) in enumerate(zip(a[:-1], b[:-1]))]
    stats = {'drift_ms': fit(drift, 0), 'end_delta_ms': float((b[-1]-a[-1])*1000), 'shots': {}}
    report['regression'] = stats
    ids = {bounds: sid for sid, bounds in timeline(candidate).items()}
    people = _people(candidate)
    assets = {r['id']: r for r in plan['assets']}
    for task, shot in zip(plan['tasks'], report['shots']):
        sid = task['shot_id']
        start, end = task['start_frame'], task['end_frame_exclusive']
        target = ids.get((start, end))
        diff = [i for i in range(start, end) if a[i] != b[i]]
        if end == len(a)-1 and a[end] != b[end]:
            diff.append(end)
        if diff:
            shot['issues'].append({'code': 'exact_pts', 'indices': diff, 'end_index_exclusive': len(a)-1})
            shot['status'] = report['status'] = 'repair'
            repair = next((r for r in report['repair_tasks'] if r['shot_id'] == sid), None)
            if repair is None:
                repair = {k: task[k] for k in ('shot_id','start_frame','end_frame_exclusive','replace_ids')}
                repair.update(action='restore_source' if task['operation']=='preserve' else 'redo_edit', reason_codes=[])
                report['repair_tasks'].append(repair)
            repair['reason_codes'].append('exact_pts')
        data = {'people': {}, 'camera': {}, 'aligned': bool(target)}
        stats['shots'][sid] = data
        if not target:
            continue
        for name in task['asset_ids']:
            asset = assets[name]
            if asset['kind'] != 'person':
                continue
            tids = {r['track_id'] for r in asset['references'] if r['shot_id']==sid}
            found = people.get((target, name), [])
            if len(tids)!=1 or len(found)!=1:
                data['people'][name] = {'status':'needs_review'}
                continue
            original = _centers(task['paths'][next(iter(tids))])
            indices = sorted(original.keys() & found[0].keys())
            data['people'][name] = {axis: segments(((i,float(a[i]),found[0][i][k]-original[i][k])
                for i in indices), report['limits']['center_normalized']) for k,axis in enumerate(('dx','dy'))}
        motion = candidate.get('motion')
        if plan['compare_motion'] and motion and motion['analysis_size']==plan['analysis_size']:
            source, actual = [motion_index(entries,(start,end)) for entries in (task['camera'],motion['shots'][target])]
            for axis in ('center_dx','center_dy'):
                total, rows = 0, []
                for i in range(start+1,end):
                    if any(index.get(i,{}).get('status')!='estimated' for index in (source,actual)):
                        total = 0
                        continue
                    total += actual[i][axis]-source[i][axis]
                    rows.append((i,float(a[i]),total))
                data['camera'][axis] = segments(rows,report['limits']['camera_px'])
                if any(group['over_limit_frames'] for group in data['camera'][axis]):
                    shot['review'].append(f'{axis} 累计平移差超限，需复核')
                    if shot['status']=='passed':
                        shot['status']='needs_review'
                    if report['status']=='passed':
                        report['status']='needs_review'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='对照实际视频逐帧精确时间、累计平移差和已关联角色中心差。末端索引表示片尾。')
    parser.add_argument('plan', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--video', type=Path)
    group.add_argument('--analysis', type=Path, help='含已确认角色轨道的成片分析，原视频仍须可读')
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
        candidate = (json.loads(args.analysis.read_text(encoding='utf-8-sig')) if args.analysis else
                     analyze_video(args.video, plan['threshold'], motion=plan['compare_motion'], visual_check=True))
        report = inspect(plan, candidate)
        print(json.dumps(report, allow_nan=False, indent=2))
        raise SystemExit(int(report['status']!='passed'))
    except (ValueError, OSError, KeyError, IndexError, TypeError, ZeroDivisionError) as exc:
        parser.error(str(exc))
