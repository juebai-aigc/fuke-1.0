"""YOLO 目标检测适配器。

支持模型：
- yolov8n: YOLOv8n（轻量，CPU）
- yolov8s: YOLOv8s（中等）
- yolov8m: YOLOv8m（高精度，需 GPU）
"""
import numpy as np

from adapters import AdapterBase


class YoloAdapter(AdapterBase):
    """YOLO 目标检测适配器。"""

    def __init__(self, model_name: str, device: dict):
        super().__init__(model_name, device)
        self.model = None

    def load(self):
        """加载 YOLO 模型。"""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics 未安装，请运行: pip install ultralytics")

        # 模型名称映射
        model_map = {
            'yolov8n': 'yolov8n.pt',
            'yolov8s': 'yolov8s.pt',
            'yolov8m': 'yolov8m.pt',
        }

        model_file = model_map.get(self.model_name, 'yolov8n.pt')
        self.model = YOLO(model_file)

        # 设备选择
        if self.device['gpu']['type'] == 'nvidia':
            self.device_str = 'cuda:0'
        else:
            self.device_str = 'cpu'

    def infer(self, frame: np.ndarray, conf: float = 0.25) -> dict:
        """对单帧图像进行目标检测。

        Args:
            frame: BGR 图像 (H, W, 3)
            conf: 置信度阈值

        Returns:
            {
                'boxes': [[x1, y1, x2, y2], ...],  # 边界框
                'scores': [float, ...],            # 置信度
                'classes': [int, ...],             # 类别 ID
                'names': [str, ...],               # 类别名称
            }
        """
        if self.model is None:
            self.load()

        # YOLO 接受 BGR 图像
        results = self.model(frame, conf=conf, device=self.device_str, verbose=False)

        boxes = []
        scores = []
        classes = []
        names = []

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                # box.xyxy: [x1, y1, x2, y2]
                # box.conf: confidence
                # box.cls: class id
                boxes.append(box.xyxy[0].cpu().numpy().tolist())
                scores.append(float(box.conf[0]))
                classes.append(int(box.cls[0]))
                names.append(results[0].names[int(box.cls[0])])

        return {
            'boxes': boxes,
            'scores': scores,
            'classes': classes,
            'names': names,
        }

    def infer_batch(self, frames: list, conf: float = 0.25) -> list:
        """对图像批次进行目标检测。"""
        results = []
        for frame in frames:
            result = self.infer(frame, conf)
            results.append(result)
        return results

    def unload(self):
        """释放模型资源。"""
        self.model = None
