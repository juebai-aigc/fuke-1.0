"""Providers 包初始化。"""
from .base import ProviderBase, ProviderRegistry, ProviderError

# 导入并注册具体 Provider
try:
    from .openai import OpenAIProvider
    ProviderRegistry.register('openai', OpenAIProvider)
except ImportError:
    pass

try:
    from .anthropic import AnthropicProvider
    ProviderRegistry.register('anthropic', AnthropicProvider)
except ImportError:
    pass

try:
    from .relay import RelayProvider
    ProviderRegistry.register('relay', RelayProvider)
except ImportError:
    pass

__all__ = ['ProviderBase', 'ProviderRegistry', 'ProviderError']
