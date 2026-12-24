"""PaddleOCR 文字识别适配器。

支持模型：
- paddleocr_mobile: PP-OCRv4-mobile（轻量，CPU）
- paddleocr_server: PP-OCRv4-server（高精度）
"""
import numpy as np

from adapters import AdapterBase


class PaddleocrAdapter(AdapterBase):
    """PaddleOCR 文字识别适配器。"""

    def __init__(self, model_name: str, device: dict):
        super().__init__(model_name, device)
        self.ocr = None

    def load(self):
        """加载 PaddleOCR 模型。"""
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError("paddleocr 未安装，请运行: pip install paddleocr paddlepaddle")

        # 根据模型名称选择配置
        if self.model_name == 'paddleocr_mobile':
            # Mobile 版本：更快，适合 CPU
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang='ch',  # 中文
                use_gpu=False,  # 强制 CPU
                show_log=False,
            )
        else:  # paddleocr_server
            # Server 版本：更高精度
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang='ch',
                use_gpu=self.device['gpu']['type'] == 'nvidia',
                show_log=False,
            )
        self.model = self.ocr

    def infer(self, frame: np.ndarray) -> dict:
        """对单帧图像进行文字识别。

        Args:
            frame: BGR 图像 (H, W, 3)

        Returns:
            {
                'texts': [str, ...],           # 识别的文本列表
                'scores': [float, ...],        # 置信度列表
                'boxes': [[[x,y],...], ...],   # 文本框坐标
            }
        """
        if self.ocr is None:
            self.load()

        # PaddleOCR 接受 BGR 图像
        result = self.ocr.ocr(frame, cls=True)

        texts = []
        scores = []
        boxes = []

        if result and result[0]:
            for line in result[0]:
                # line: [[box], (text, score)]
                box = line[0]
                text_info = line[1]
                if text_info:
                    texts.append(text_info[0])
                    scores.append(text_info[1])
                    boxes.append(box)

        return {
            'texts': texts,
            'scores': scores,
            'boxes': boxes,
        }

    def infer_batch(self, frames: list) -> list:
        """对图像批次进行文字识别。"""
        results = []
        for frame in frames:
            result = self.infer(frame)
            results.append(result)
        return results

    def unload(self):
        """释放模型资源。"""
        self.ocr = None
        self.model = None
