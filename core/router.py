"""核心路由和降级管理。"""
import logging
from typing import Optional, Dict, Any, List
from pathlib import Path

from providers.base import ProviderBase, ProviderRegistry, ProviderError
from config import Config, load_config

logger = logging.getLogger(__name__)


class ProviderRouter:
    """Provider 自动路由器。"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self._providers: Dict[str, ProviderBase] = {}
        self._init_providers()

    def _init_providers(self):
        """初始化所有可用 Provider。"""
        for name in ProviderRegistry.list_providers():
            provider_config = self.config.get(f'providers.{name}', {})
            if not provider_config.get('enabled', False):
                continue

            # 构建 provider 配置
            provider_data = {
                'api_key': self.config.get_api_key(name),
                'base_url': self.config.get_base_url(name),
                'models': provider_config.get('models', {})
            }

            try:
                provider = ProviderRegistry.create(name, provider_data)
                if provider and provider.is_available():
                    self._providers[name] = provider
                    logger.info(f"Provider {name} 已初始化")
            except Exception as e:
                logger.warning(f"Provider {name} 初始化失败: {e}")

    def get_provider(self, name: str) -> Optional[ProviderBase]:
        """获取指定 Provider。"""
        return self._providers.get(name)

    def list_available(self) -> List[str]:
        """列出所有可用 Provider。"""
        return list(self._providers.keys())

    def call_vision(self, image_path: str, prompt: str, preferred: Optional[str] = None) -> Dict[str, Any]:
        """调用视觉理解 API，自动选择 Provider。

        Args:
            image_path: 图像路径
            prompt: 文本提示
            preferred: 首选 Provider 名称

        Returns:
            API 响应
        """
        # 确定调用顺序
        providers_order = self._get_provider_order(preferred)

        for provider_name in providers_order:
            provider = self._providers.get(provider_name)
            if provider is None:
                continue

            try:
                logger.info(f"使用 {provider_name} 进行视觉理解")
                return provider.call_vision(image_path, prompt)
            except Exception as e:
                logger.warning(f"{provider_name} 视觉调用失败: {e}")
                continue

        raise ProviderError("所有视觉 Provider 调用失败")

    def call_generation(self, image_path: str, prompt: str, preferred: Optional[str] = None) -> Dict[str, Any]:
        """调用图像/视频生成 API。

        Args:
            image_path: 输入图像路径
            prompt: 生成提示
            preferred: 首选 Provider 名称

        Returns:
            生成结果
        """
        providers_order = self._get_provider_order(preferred)

        for provider_name in providers_order:
            provider = self._providers.get(provider_name)
            if provider is None:
                continue

            try:
                logger.info(f"使用 {provider_name} 进行图像生成")
                return provider.call_generation(image_path, prompt)
            except Exception as e:
                logger.warning(f"{provider_name} 生成调用失败: {e}")
                continue

        raise ProviderError("所有生成 Provider 调用失败")

    def call_ocr(self, image_path: str, preferred: Optional[str] = None) -> List[Dict[str, Any]]:
        """调用 OCR API。

        Args:
            image_path: 图像路径
            preferred: 首选 Provider 名称

        Returns:
            OCR 结果
        """
        providers_order = self._get_provider_order(preferred)

        for provider_name in providers_order:
            provider = self._providers.get(provider_name)
            if provider is None:
                continue

            try:
                logger.info(f"使用 {provider_name} 进行 OCR")
                return provider.call_ocr(image_path)
            except Exception as e:
                logger.warning(f"{provider_name} OCR 调用失败: {e}")
                continue

        raise ProviderError("所有 OCR Provider 调用失败")

    def _get_provider_order(self, preferred: Optional[str] = None) -> List[str]:
        """确定 Provider 调用顺序。

        Args:
            preferred: 首选 Provider

        Returns:
            Provider 名称列表
        """
        all_providers = list(self._providers.keys())

        if preferred and preferred in all_providers:
            # 首选 Provider 优先，其余按配置顺序
            others = [p for p in all_providers if p != preferred]
            return [preferred] + others

        # 按配置顺序：openai > anthropic > relay
        priority = ['openai', 'anthropic', 'relay']
        ordered = []
        for p in priority:
            if p in all_providers:
                ordered.append(p)
        # 添加未在优先级列表中的
        for p in all_providers:
            if p not in ordered:
                ordered.append(p)

        return ordered


class FallbackManager:
    """降级管理器：API 失败时回退到本地模型。"""

    def __init__(self, router: ProviderRouter):
        self.router = router
        self.local_providers = {}

    def register_local(self, name: str, provider):
        """注册本地 Provider。"""
        self.local_providers[name] = provider

    def call_with_fallback(self, task: str, *args, **kwargs) -> Any:
        """调用 API，失败时回退本地。

        Args:
            task: 任务类型（vision/generation/ocr）
            *args, **kwargs: 传递给 Provider 的参数

        Returns:
            结果
        """
        try:
            # 尝试 API
            if task == 'vision':
                return self.router.call_vision(*args, **kwargs)
            elif task == 'generation':
                return self.router.call_generation(*args, **kwargs)
            elif task == 'ocr':
                return self.router.call_ocr(*args, **kwargs)
        except ProviderError as e:
            logger.warning(f"API 调用失败，尝试本地兜底: {e}")

        # 回退本地
        for name, provider in self.local_providers.items():
            try:
                if task == 'vision':
                    return provider.call_vision(*args, **kwargs)
                elif task == 'generation':
                    return provider.call_generation(*args, **kwargs)
                elif task == 'ocr':
                    return provider.call_ocr(*args, **kwargs)
            except Exception as e:
                logger.warning(f"本地 Provider {name} 调用失败: {e}")
                continue

        raise ProviderError(f"所有 Provider（API 和本地）调用失败: {task}")
