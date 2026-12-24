"""MiDa 深度估计适配器。

支持模型：
- midas_small: MiDa-Small（轻量，CPU 可用）
- midas_base: MiDa-Base（中等精度）
- midas_large: MiDa-Large（高精度，需 GPU）
"""
import numpy as np

from adapters import AdapterBase


class MidasAdapter(AdapterBase):
    """MiDa 深度估计适配器。"""

    def __init__(self, model_name: str, device: dict):
        super().__init__(model_name, device)
        self.model = None
        self.transform = None
        self.device_obj = None

    def load(self):
        """加载 MiDa 模型。"""
        try:
            import torch
            import cv2
        except ImportError as e:
            raise ImportError(f"依赖未安装: {e}")

        # 根据模型名称选择
        if self.model_name == 'midas_small':
            model_type = 'MiDa_small'
        elif self.model_name == 'midas_base':
            model_type = 'DPT_Hybrid'
        else:  # midas_large
            model_type = 'DPT_Large'

        # 加载 MiDa 模型
        self.model = torch.hub.load('intel-isl/MiDa', model_type)

        # 设备选择
        if self.device['gpu']['type'] == 'nvidia' and torch.cuda.is_available():
            self.device_obj = torch.device('cuda')
            self.model = self.model.to(self.device_obj)
        else:
            self.device_obj = torch.device('cpu')

        self.model.eval()

        # 图像预处理
        self.transform = self._get_transform()

    def _get_transform(self):
        """获取图像预处理变换。"""
        import torch
        from torchvision import transforms

        # MiDa 使用的预处理
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        return transform

    def infer(self, frame: np.ndarray) -> np.ndarray:
        """对单帧图像进行深度估计。

        Args:
            frame: BGR 图像 (H, W, 3)

        Returns:
            深度图 (H, W)，浮点数，值越大越近
        """
        if self.model is None:
            self.load()

        import torch
        import cv2

        # BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 调整大小（MiDa 要求特定尺寸）
        h, w = frame_rgb.shape[:2]
        # 保持宽高比，调整到 384x384 或更大
        if max(h, w) > 384:
            scale = 384 / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
        else:
            new_h, new_w = h, w

        frame_resized = cv2.resize(frame_rgb, (new_w, new_h))

        # 预处理
        input_tensor = self.transform(frame_resized).unsqueeze(0).to(self.device_obj)

        # 推理
        with torch.no_grad():
            prediction = self.model(input_tensor)

        # 后处理：归一化到 0-1
        depth = prediction.squeeze().cpu().numpy()
        depth = (depth - depth.min()) / (depth.max() - depth.min())

        # 恢复原始尺寸
        depth = cv2.resize(depth, (w, h))

        return depth

    def infer_batch(self, frames: list) -> list:
        """对图像批次进行深度估计。

        Args:
            frames: BGR 图像列表

        Returns:
            深度图列表
        """
        results = []
        for frame in frames:
            depth = self.infer(frame)
            results.append(depth)
        return results

    def unload(self):
        """释放模型资源。"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.device_obj is not None:
            import torch
            if self.device_obj.type == 'cuda':
                torch.cuda.empty_cache()
            self.device_obj = None
        self.transform = None
