"""模型注册表：声明各模型的能力、最低要求、最优配置。

模型按 tier 分级：low / medium / high / extreme
设备能力不足时自动降级到低一级。
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelSpec:
    """模型规格声明。"""
    name: str                    # 模型标识符
    tier: str                    # low / medium / high / extreme
    min_ram_gb: float            # 最低内存要求
    min_vram_gb: float           # 最低显存要求（0 表示不需要 GPU）
    requires_gpu: bool           # 是否必须 GPU
    description: str             # 模型描述
    adapter: str                 # 适配器模块名


# 模型注册表：按功能分类
MODELS = {
    'pose': [
        ModelSpec('mediapipe_lite', 'low', 2.0, 0, False, 'MediaPipe Pose Lite - 33点2D', 'mediapipe'),
        ModelSpec('mediapipe_full', 'medium', 4.0, 0, False, 'MediaPipe Pose Full - 33点2D+3D', 'mediapipe'),
        ModelSpec('rtmpose_m', 'high', 8.0, 4.0, True, 'RTMPose-m - 133点2D+3D', 'rtmpose'),
    ],
    'depth': [
        ModelSpec('midas_small', 'low', 4.0, 0, False, 'MiDa-Small - 深度估计', 'midas'),
        ModelSpec('midas_base', 'medium', 8.0, 0, False, 'MiDa-Base - 深度估计', 'midas'),
        ModelSpec('midas_large', 'high', 12.0, 6.0, True, 'MiDa-Large - 高精度深度', 'midas'),
    ],
    'ocr': [
        ModelSpec('paddleocr_mobile', 'low', 2.0, 0, False, 'PaddleOCR PP-OCRv4-mobile', 'paddleocr'),
        ModelSpec('paddleocr_server', 'medium', 4.0, 0, False, 'PaddleOCR PP-OCRv4-server', 'paddleocr'),
    ],
    'detection': [
        ModelSpec('yolov8n', 'low', 2.0, 0, False, 'YOLOv8n - 80类检测', 'yolo'),
        ModelSpec('yolov8s', 'medium', 4.0, 0, False, 'YOLOv8s - 80类检测', 'yolo'),
        ModelSpec('yolov8m', 'high', 8.0, 4.0, True, 'YOLOv8m - 80类检测', 'yolo'),
        ModelSpec('groundingdino_tiny', 'extreme', 16.0, 8.0, True, 'GroundingDINO-Tiny - 开放词汇', 'groundingdino'),
    ],
    'segmentation': [
        ModelSpec('pp_humanseg', 'low', 2.0, 0, False, 'PP-HumanSeg - 人物分割', 'person_masks'),
        ModelSpec('mobilesam', 'medium', 4.0, 0, False, 'MobileSAM - 通用分割', 'mobilesam'),
        ModelSpec('sam_huge', 'high', 8.0, 6.0, True, 'SAM-Huge - 高精度分割', 'sam'),
    ],
    'face': [
        ModelSpec('scrfd_500mf', 'low', 1.0, 0, False, 'SCRFD-500MF - 人脸检测', 'scrfd'),
        ModelSpec('retinaface', 'medium', 2.0, 0, False, 'RetinaFace - 人脸检测+关键点', 'retinaface'),
    ],
    'image_caption': [
        ModelSpec('blip_base', 'low', 4.0, 0, False, 'BLIP-base - 图像描述', 'blip'),
        ModelSpec('florence2_base', 'medium', 8.0, 0, False, 'Florence-2-base - 多任务理解', 'florence'),
        ModelSpec('florence2_large', 'high', 12.0, 6.0, True, 'Florence-2-large - 高精度理解', 'florence'),
    ],
}

# 设备等级到模型等级的映射
TIER_ORDER = ['low', 'medium', 'high', 'extreme']


def get_model_spec(task: str, model_name: str) -> Optional[ModelSpec]:
    """获取指定任务的模型规格。"""
    models = MODELS.get(task, [])
    for m in models:
        if m.name == model_name:
            return m
    return None


def list_models(task: str) -> list:
    """列出指定任务的所有可用模型。"""
    return MODELS.get(task, [])


def get_tier_index(tier: str) -> int:
    """获取设备等级索引。"""
    try:
        return TIER_ORDER.index(tier)
    except ValueError:
        return 0
