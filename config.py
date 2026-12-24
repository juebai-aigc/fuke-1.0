"""配置管理：安全加载 API 配置，支持环境变量和本地覆盖。

安全原则：
- 不硬编码真实 API key
- key 通过环境变量或本地加密文件提供
- 默认配置安全（API 禁用，本地启用）
"""
import json
import os
from pathlib import Path
from typing import Optional, Dict, Any


class ConfigError(Exception):
    """配置错误。"""
    pass


class Config:
    """配置管理器。"""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or Path('config.json')
        self._config = None
        self._load()

    def _load(self):
        """加载配置文件。"""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._config = json.load(f)
            except json.JSONDecodeError as e:
                raise ConfigError(f"配置文件 JSON 格式错误: {e}")
        else:
            # 使用默认配置
            self._config = self._default_config()

    def _default_config(self) -> Dict[str, Any]:
        """返回默认安全配置。"""
        return {
            "providers": {
                "openai": {
                    "enabled": False,  # 默认禁用，需要用户显式启用
                    "api_key_env": "OPENAI_API_KEY",
                    "base_url": "https://api.openai.com/v1",
                    "models": {
                        "vision": "gpt-4o",
                        "generation": "dall-e-3"
                    }
                },
                "anthropic": {
                    "enabled": False,
                    "api_key_env": "ANTHROPIC_API_KEY",
                    "base_url": "https://api.anthropic.com/v1",
                    "models": {
                        "vision": "claude-3-5-sonnet-20241022"
                    }
                },
                "relay": {
                    "enabled": False,
                    "base_url_env": "RELAY_BASE_URL",
                    "api_key_env": "RELAY_API_KEY",
                    "models": {
                        "vision": "gpt-4o-mini",
                        "generation": "runway-gen3"
                    }
                }
            },
            "preferences": {
                "cost": "balanced",      # low / balanced / high
                "speed": "balanced",     # fast / balanced / quality
                "fallback": "local",     # API 失败时回退本地
                "language": "zh"         # zh / en
            },
            "local_models": {
                "enabled": True,          # 本地模型兜底
                "pose": "auto",
                "depth": "auto",
                "ocr": "auto",
                "detection": "auto",
                "segmentation": "auto",
                "face": "auto"
            }
        }

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点号路径。"""
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def set(self, key: str, value: Any):
        """设置配置值。"""
        keys = key.split('.')
        current = self._config
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        current[keys[-1]] = value

    def save(self):
        """保存配置到文件。"""
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self._config, f, ensure_ascii=False, indent=2)
            f.write('\n')

    def get_api_key(self, provider: str) -> Optional[str]:
        """从环境变量获取 API key。

        Args:
            provider: 提供商名称（openai/anthropic/relay）

        Returns:
            API key 或 None
        """
        provider_config = self.get(f'providers.{provider}', {})
        if not provider_config.get('enabled', False):
            return None

        # 优先从环境变量读取
        env_var = provider_config.get('api_key_env')
        if env_var:
            key = os.environ.get(env_var)
            if key:
                return key

        # 备用：从配置文件读取（不推荐，但支持）
        direct_key = provider_config.get('api_key')
        if direct_key:
            return direct_key

        return None

    def get_base_url(self, provider: str) -> Optional[str]:
        """获取 API base URL。

        Args:
            provider: 提供商名称

        Returns:
            base URL 或 None（使用默认）
        """
        provider_config = self.get(f'providers.{provider}', {})
        if not provider_config.get('enabled', False):
            return None

        # 优先从环境变量读取（中转站）
        env_var = provider_config.get('base_url_env')
        if env_var:
            url = os.environ.get(env_var)
            if url:
                return url

        # 使用配置文件中的 URL
        return provider_config.get('base_url')

    def get_model(self, provider: str, task: str) -> Optional[str]:
        """获取指定提供商的模型名称。

        Args:
            provider: 提供商名称
            task: 任务类型（vision/generation）

        Returns:
            模型名称或 None
        """
        return self.get(f'providers.{provider}.models.{task}')

    def is_provider_enabled(self, provider: str) -> bool:
        """检查提供商是否启用。"""
        return self.get(f'providers.{provider}.enabled', False)

    def validate(self) -> list:
        """验证配置，返回错误列表。"""
        errors = []

        # 检查至少有一个提供商启用或本地模型启用
        providers_enabled = any(
            self.is_provider_enabled(p) for p in ['openai', 'anthropic', 'relay']
        )
        local_enabled = self.get('local_models.enabled', True)

        if not providers_enabled and not local_enabled:
            errors.append("至少需要启用一个 API 提供商或本地模型")

        # 检查启用的提供商是否有 API key
        for provider in ['openai', 'anthropic', 'relay']:
            if self.is_provider_enabled(provider):
                key = self.get_api_key(provider)
                if not key:
                    errors.append(f"{provider} 已启用但未找到 API key（环境变量: {self.get(f'providers.{provider}.api_key_env')}）")

        return errors


def load_config(path: Optional[str] = None) -> Config:
    """加载配置文件。

    Args:
        path: 配置文件路径，默认 config.json

    Returns:
        Config 实例
    """
    config_path = Path(path) if path else Path('config.json')
    return Config(config_path)
