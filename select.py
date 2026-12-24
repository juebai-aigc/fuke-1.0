"""模型自动选择：根据设备能力和任务需求选择最优模型。

选择逻辑：
1. 过滤掉不满足硬件要求的模型
2. 按设备等级匹配，选择同级或更低级的最高精度模型
3. 支持用户覆盖配置
"""
from typing import Optional

from device import detect_device, get_device_tier
from models import MODELS, ModelSpec, TIER_ORDER, get_tier_index, get_model_spec


def check_requirements(spec: ModelSpec, device: dict) -> bool:
    """检查模型是否满足设备要求。"""
    # 检查内存
    if device['ram_gb'] < spec.min_ram_gb:
        return False
    # 检查显存（如果需要 GPU）
    if spec.requires_gpu:
        gpu = device['gpu']
        if gpu['type'] is None:
            return False
        if gpu.get('vram_gb', 0) < spec.min_vram_gb:
            return False
    # 检查 CPU 核心数（可选，用于某些模型）
    return True


def select_model(task: str, device: Optional[dict] = None,
                 override: Optional[str] = None) -> Optional[ModelSpec]:
    """为指定任务选择最优模型。

    Args:
        task: 任务类型（pose/depth/ocr/detection/segmentation/face/image_caption）
        device: 设备画像，不传则自动检测
        override: 用户指定的模型名，优先使用

    Returns:
        ModelSpec 或 None（如果没有可用模型）
    """
    if device is None:
        device = detect_device()

    # 用户覆盖
    if override and override != 'auto':
        spec = get_model_spec(task, override)
        if spec:
            if check_requirements(spec, device):
                return spec
            # 覆盖模型不满足要求，回退到自动选择
        # 如果覆盖模型不存在或不满足要求，继续自动选择

    # 获取设备等级
    device_tier = get_device_tier(device)
    device_tier_idx = get_tier_index(device_tier)

    # 获取候选模型
    candidates = MODELS.get(task, [])
    if not candidates:
        return None

    # 过滤满足要求的模型
    feasible = [m for m in candidates if check_requirements(m, device)]
    if not feasible:
        return None

    # 按等级排序，选择同级或更低级的最高精度
    # 设备等级越高，可用模型等级越高
    best = None
    best_idx = -1
    for m in feasible:
        m_idx = get_tier_index(m.tier)
        # 优先选择不超过设备等级的最高级模型
        if m_idx <= device_tier_idx and m_idx > best_idx:
            best = m
            best_idx = m_idx

    # 如果没有同级或更低级，选择最低级可用模型
    if best is None:
        best = min(feasible, key=lambda m: get_tier_index(m.tier))

    return best


def select_all_models(device: Optional[dict] = None,
                      overrides: Optional[dict] = None) -> dict:
    """为所有任务选择模型。

    Args:
        device: 设备画像
        overrides: 用户覆盖配置，如 {'pose': 'mediapipe_full', 'depth': 'auto'}

    Returns:
        {task: ModelSpec or None}
    """
    if device is None:
        device = detect_device()
    if overrides is None:
        overrides = {}

    result = {}
    for task in MODELS.keys():
        override = overrides.get(task, 'auto')
        result[task] = select_model(task, device, override)

    return result


def format_selection(selection: dict) -> str:
    """格式化模型选择结果为可读字符串。"""
    lines = []
    for task, spec in selection.items():
        if spec:
            lines.append(f"{task}: {spec.name} ({spec.tier}) - {spec.description}")
        else:
            lines.append(f"{task}: 无可用模型")
    return '\n'.join(lines)


if __name__ == '__main__':
    device = detect_device()
    print(f"设备等级: {device['tier']}")
    print(f"GPU: {device['gpu']['name']} ({device['gpu']['vram_gb']:.1f}GB)")
    print(f"内存: {device['ram_gb']:.1f}GB")
    print(f"CPU: {device['cpu_cores']} 核")
    print()

    selection = select_all_models(device)
    print("模型选择结果:")
    print(format_selection(selection))
