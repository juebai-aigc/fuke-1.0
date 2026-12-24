"""Provider 抽象基类和注册表。"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import os


class ProviderError(Exception):
    """Provider 调用错误。"""
    pass


class ProviderBase(ABC):
    """API Provider 抽象基类。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.name = self.__class__.__name__

    @abstractmethod
    def call_vision(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用视觉理解 API。

        Args:
            image_path: 图像文件路径
            prompt: 文本提示

        Returns:
            解析后的响应数据
        """
        pass

    @abstractmethod
    def call_generation(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用图像/视频生成 API。

        Args:
            image_path: 输入图像路径（可选）
            prompt: 生成提示

        Returns:
            生成结果数据
        """
        pass

    @abstractmethod
    def call_ocr(self, image_path: str) -> List[Dict[str, Any]]:
        """调用 OCR API。

        Args:
            image_path: 图像文件路径

        Returns:
            OCR 结果列表
        """
        pass

    def is_available(self) -> bool:
        """检查 Provider 是否可用（有 API key）。"""
        return True


class ProviderRegistry:
    """Provider 注册表。"""

    _providers: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, provider_class: type):
        """注册 Provider 类。"""
        cls._providers[name] = provider_class

    @classmethod
    def get(cls, name: str) -> Optional[type]:
        """获取 Provider 类。"""
        return cls._providers.get(name)

    @classmethod
    def list_providers(cls) -> List[str]:
        """列出所有已注册的 Provider。"""
        return list(cls._providers.keys())

    @classmethod
    def create(cls, name: str, config: Dict[str, Any]) -> Optional[ProviderBase]:
        """创建 Provider 实例。"""
        provider_class = cls.get(name)
        if provider_class is None:
            return None
        return provider_class(config)
