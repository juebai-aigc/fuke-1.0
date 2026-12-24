"""SCRFD 人脸检测适配器。

支持模型：
- scrfd_500mf: SCRFD-500MF（轻量，CPU）
"""
import numpy as np

from adapters import AdapterBase


class ScrfdAdapter(AdapterBase):
    """SCRFD 人脸检测适配器。"""

    def __init__(self, model_name: str, device: dict):
        super().__init__(model_name, device)
        self.detector = None

    def load(self):
        """加载 SCRFD 模型。"""
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            raise ImportError("insightface 未安装，请运行: pip install insightface")

        # SCRFD 配置
        self.detector = FaceAnalysis(
            name='scrfd',  # 或 'buffalo_l' 等
            providers=['CPUExecutionProvider'] if self.device['gpu']['type'] is None else ['CUDAExecutionProvider'],
        )
        self.detector.prepare(ctx_id=0, det_size=(640, 640))
        self.model = self.detector

    def infer(self, frame: np.ndarray) -> dict:
        """对单帧图像进行人脸检测。

        Args:
            frame: BGR 图像 (H, W, 3)

        Returns:
            {
                'faces': [
                    {
                        'bbox': [x1, y1, x2, y2],
                        'score': float,
                        'landmarks': [[x, y], ...],  # 5个关键点
                        'embedding': [float, ...],   # 特征向量（如果可用）
                    },
                    ...
                ]
            }
        """
        if self.detector is None:
            self.load()

        # InsightFace 接受 BGR 图像
        faces = self.detector.get(frame)

        results = []
        for face in faces:
            result = {
                'bbox': face.bbox.tolist(),
                'score': float(face.det_score),
                'landmarks': face.kps.tolist() if face.kps is not None else None,
                'embedding': face.normed_embedding.tolist() if hasattr(face, 'normed_embedding') else None,
            }
            results.append(result)

        return {'faces': results}

    def infer_batch(self, frames: list) -> list:
        """对图像批次进行人脸检测。"""
        results = []
        for frame in frames:
            result = self.infer(frame)
            results.append(result)
        return results

    def unload(self):
        """释放模型资源。"""
        self.detector = None
        self.model = None
