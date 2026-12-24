"""MediaPipe 姿态估计适配器。

支持模型：
- mediapipe_lite: MediaPipe Pose Lite（33点2D）
- mediapipe_full: MediaPipe Pose Full（33点2D+3D）
"""
import numpy as np

from adapters import AdapterBase


class MediapipeAdapter(AdapterBase):
    """MediaPipe 姿态估计适配器。"""

    def __init__(self, model_name: str, device: dict):
        super().__init__(model_name, device)
        self.mp_pose = None
        self.pose = None

    def load(self):
        """加载 MediaPipe Pose 模型。"""
        try:
            import mediapipe as mp
        except ImportError:
            raise ImportError("mediapipe 未安装，请运行: pip install mediapipe")

        self.mp_pose = mp.solutions.pose
        # 根据模型名称选择配置
        if self.model_name == 'mediapipe_lite':
            # Lite 模型：静态图像，更快
            self.pose = self.mp_pose.Pose(
                static_image_mode=True,
                model_complexity=0,  # 0=lite, 1=full, 2=heavy
                enable_segmentation=False,
                min_detection_confidence=0.5,
            )
        else:  # mediapipe_full
            # Full 模型：视频模式，支持 3D
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
            )
        self.model = self.pose

    def infer(self, frame: np.ndarray) -> dict:
        """对单帧图像进行姿态估计。

        Args:
            frame: BGR 图像 (H, W, 3)

        Returns:
            {
                'landmarks': [[x, y, z], ...],  # 33个关键点，归一化坐标
                'world_landmarks': [[x, y, z], ...],  # 3D坐标（如果可用）
                'segmentation_mask': np.ndarray,  # 分割掩码（如果启用）
            }
        """
        if self.pose is None:
            self.load()

        # 转换为 RGB
        frame_rgb = frame[:, :, ::-1]
        results = self.pose.process(frame_rgb)

        output = {
            'landmarks': None,
            'world_landmarks': None,
            'segmentation_mask': None,
        }

        if results.pose_landmarks:
            # 提取 2D 关键点（归一化坐标）
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z])
            output['landmarks'] = np.array(landmarks)

        if results.pose_world_landmarks:
            # 提取 3D 关键点
            world_landmarks = []
            for lm in results.pose_world_landmarks.landmark:
                world_landmarks.append([lm.x, lm.y, lm.z])
            output['world_landmarks'] = np.array(world_landmarks)

        if results.segmentation_mask is not None:
            output['segmentation_mask'] = results.segmentation_mask

        return output

    def infer_video(self, frames: list) -> list:
        """对视频帧序列进行姿态估计。

        Args:
            frames: BGR 图像列表

        Returns:
            姿态估计结果列表
        """
        results = []
        for frame in frames:
            result = self.infer(frame)
            results.append(result)
        return results

    def unload(self):
        """释放模型资源。"""
        if self.pose:
            self.pose.close()
        self.pose = None
        self.mp_pose = None
        self.model = None
