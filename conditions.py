"""结构化条件提取：把视频分析结果转换为生成模型可用的控制信号。

不是"反推提示词"，而是提取几何、运动、遮挡等可计算条件。
每个镜头输出一份 condition JSON，供 generators.py 的适配器消费。
"""
import json
from pathlib import Path


def extract_conditions(plan, analysis):
    """从已验证的 plan + analysis 提取逐镜头条件。

    返回 {shot_id: condition_dict}，每个 condition 包含：
    - camera: 运镜参数序列（平移、旋转、缩放）
    - subjects: 主体轨迹（归一化 bbox 序列）
    - masks: 蒙版文件路径（如果已生成）
    - timing: 帧数、时长、时间基准
    - constraints: 锁定区域、保护区域
    """
    conditions = {}
    ranges = {t['shot_id']: (t['start_frame'], t['end_frame_exclusive'])
              for t in plan['tasks']}

    for shot in analysis['shots']:
        sid = shot['id']
        task = next(t for t in plan['tasks'] if t['shot_id'] == sid)
        start, end = ranges[sid]

        # 运镜条件：取该镜头的 camera 序列
        camera = task.get('camera', [])
        camera_cond = []
        for entry in camera:
            if entry.get('status') == 'reliable':
                camera_cond.append({
                    'frame': entry['frame'],
                    'dx': entry.get('dx', 0),
                    'dy': entry.get('dy', 0),
                    'rotation': entry.get('rotation', 0),
                    'scale': entry.get('scale', 1.0),
                })

        # 主体轨迹条件
        subject_conds = {}
        for tid, path in task.get('paths', {}).items():
            if path:
                subject_conds[tid] = [
                    {'frame': p['frame'], 'bbox': p['bbox']}
                    for p in path
                ]

        # 遮挡/互动条件
        interactions = task.get('interactions', [])

        conditions[sid] = {
            'shot_id': sid,
            'start_frame': start,
            'end_frame_exclusive': end,
            'frame_count': end - start,
            'duration_ms': shot['end_ms'] - shot['start_ms'],
            'camera': camera_cond,
            'subjects': subject_conds,
            'interactions': interactions,
            'replace_ids': task.get('replace_ids', []),
            'operation': task.get('operation', 'preserve'),
            'locks': plan.get('locks', []),
        }

    return conditions


def condition_to_prompt(condition, asset_desc=''):
    """把结构化条件转成生成模型的高级语义指令。

    这不是反推提示词，而是把已有约束转成模型能理解的指令。
    具体控制信号（姿态、深度、参考图）由适配器单独处理。
    """
    parts = []
    if condition['operation'] == 'preserve':
        parts.append('保持原样，不修改')
    else:
        parts.append(f'替换 {asset_desc}，保持动作、构图、运镜不变')

    # 运镜描述
    if condition['camera']:
        avg_dx = sum(c['dx'] for c in condition['camera']) / len(condition['camera'])
        avg_dy = sum(c['dy'] for c in condition['camera']) / len(condition['camera'])
        if abs(avg_dx) > 0.5 or abs(avg_dy) > 0.5:
            direction = []
            if avg_dx > 0:
                direction.append('向右')
            elif avg_dx < 0:
                direction.append('向左')
            if avg_dy > 0:
                direction.append('向下')
            elif avg_dy < 0:
                direction.append('向上')
            parts.append(f'镜头{"、".join(direction)}移动')

    # 主体数量
    n_subjects = len(condition['subjects'])
    if n_subjects > 0:
        parts.append(f'{n_subjects}个主体')

    return '；'.join(parts) if parts else '按原样处理'


def save_conditions(conditions, path):
    """保存条件到 JSON 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(conditions, f, ensure_ascii=False, indent=2)
        f.write('\n')


def load_conditions(path):
    """加载条件文件。"""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
