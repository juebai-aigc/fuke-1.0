"""Sklii 模型适配器包。

提供统一接口的本地模型推理适配器：
- mediapipe: 姿态估计
- midas: 深度估计
- paddleocr: 文字识别
- yolo: 目标检测
- scrfd: 人脸检测
"""
from adapters import AdapterBase, get_adapter

__all__ = ['AdapterBase', 'get_adapter']
