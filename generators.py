"""生成模型适配层：按镜头类型路由到本地替换或外部生成服务。

当前仅实现本地蒙版合成适配器；外部模型适配器通过注册表扩展，
调用方需显式提供配置，不在此文件内发起网络请求。
"""
import json
from pathlib import Path


# 能力注册表：每个适配器声明自己能处理的镜头特征与输入要求。
# 新增适配器只需实现 generate(task, context) -> Path 或 None。
ADAPTERS = {}


def register(name):
    def decorator(fn):
        ADAPTERS[name] = fn
        return fn
    return decorator


def _route_key(task, plan):
    """为镜头生成路由键：优先使用 asset kind + 操作类型。"""
    kinds = sorted({a['kind'] for a in plan['assets']
                    if a['id'] in task['replace_ids']})
    return '+'.join(kinds) if kinds else 'preserve'


def select_adapter(task, plan, overrides=None):
    """按任务与计划选择适配器。

    overrides: {shot_id: adapter_name} 强制指定；否则按路由键查找。
    返回适配器名称；找不到返回 None。
    """
    if overrides and task['shot_id'] in overrides:
        return overrides[task['shot_id']]
    key = _route_key(task, plan)
    # 路由规则：person/scene 替换走 local_composite；preserve 无需生成。
    if key == 'preserve':
        return None
    if 'person' in key or 'scene' in key:
        return 'local_composite'
    return None


def generate_shot(task, plan, context):
    """对单个镜头执行生成适配器。

    context 需包含：source, state_root, layers_root, plan。
    返回生成的镜头缓存文件路径或 None（表示无需生成）。
    """
    adapter_name = select_adapter(task, plan, context.get('overrides'))
    if adapter_name is None:
        return None
    adapter = ADAPTERS.get(adapter_name)
    if adapter is None:
        raise ValueError(f'未注册的生成适配器：{adapter_name}')
    return adapter(task, plan, context)


# ---------------------------------------------------------------------------
# 内置适配器
# ---------------------------------------------------------------------------

@register('local_composite')
def _local_composite(task, plan, context):
    """本地蒙版合成：委托给 executor._render 保证行为一致。

    这是当前唯一实现的生成路径，不调用外部模型。
    """
    from executor import _layers, _render
    import av, cv2, numpy as np

    source = Path(context['source'])
    state_root = Path(context['state_root'])
    layers_root = Path(context['layers_root'])
    assets = {a['id']: a for a in plan['assets']}

    sid = task['shot_id']
    dest = state_root / 'cache' / f'{sid}.rgb'
    dest.parent.mkdir(parents=True, exist_ok=True)

    # 如果提供了 conditions，写入条件文件
    if 'conditions' in context and sid in context['conditions']:
        cond_dir = state_root / 'conditions'
        cond_dir.mkdir(exist_ok=True)
        cond_path = cond_dir / f'{sid}.json'
        if not cond_path.exists():
            with cond_path.open('x', encoding='utf-8') as f:
                json.dump(context['conditions'][sid], f, ensure_ascii=False, indent=2)
                f.write('\n')

    layers = _layers(task, assets, layers_root)
    _render(source, task, layers, dest, av, np, cv2)
    return dest
