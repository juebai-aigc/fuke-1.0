"""中转站通用 Provider（OpenAI 兼容格式）。"""
import os
import json
import base64
from pathlib import Path
from typing import Optional, Dict, Any, List

try:
    import requests
except ImportError:
    requests = None

from .base import ProviderBase, ProviderError


class RelayProvider(ProviderBase):
    """中转站通用 Provider，支持 OpenAI 兼容 API。"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get('api_key') or os.environ.get(config.get('api_key_env', 'RELAY_API_KEY'))
        self.base_url = config.get('base_url') or os.environ.get(config.get('base_url_env', 'RELAY_BASE_URL'))
        self.models = config.get('models', {})

    def is_available(self) -> bool:
        """检查是否有 API key 和 base URL。"""
        return bool(self.api_key and self.base_url)

    def _headers(self) -> Dict[str, str]:
        """构建请求头。"""
        return {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }

    def _encode_image(self, image_path: str) -> str:
        """将图像编码为 base64。"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def call_vision(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用视觉理解 API（OpenAI 兼容格式）。"""
        if not self.is_available():
            raise ProviderError("中转站 API 配置不完整")

        if requests is None:
            raise ProviderError("requests 库未安装")

        model = self.models.get('vision', 'gpt-4o-mini')
        image_b64 = self._encode_image(image_path)

        payload = {
            'model': model,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': prompt
                        },
                        {
                            'type': 'image_url',
                            'image_url': {
                                'url': f'data:image/jpeg;base64,{image_b64}'
                            }
                        }
                    ]
                }
            ],
            'max_tokens': 1000
        }

        try:
            response = requests.post(
                f'{self.base_url}/chat/completions',
                headers=self._headers(),
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return {
                'success': True,
                'text': result['choices'][0]['message']['content'],
                'model': model,
                'usage': result.get('usage', {})
            }
        except Exception as e:
            raise ProviderError(f"中转站 vision API 调用失败: {e}")

    def call_generation(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用图像/视频生成 API。"""
        if not self.is_available():
            raise ProviderError("中转站 API 配置不完整")

        if requests is None:
            raise ProviderError("requests 库未安装")

        model = self.models.get('generation', 'runway-gen3')

        # 尝试 OpenAI 兼容的图像生成格式
        payload = {
            'model': model,
            'prompt': prompt,
            'n': 1,
            'size': '1024x1024',
            'response_format': 'url'
        }

        try:
            response = requests.post(
                f'{self.base_url}/images/generations',
                headers=self._headers(),
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            return {
                'success': True,
                'url': result['data'][0]['url'],
                'model': model
            }
        except Exception as e:
            # 某些中转站可能使用不同的 API 格式
            raise ProviderError(f"中转站 generation API 调用失败: {e}")

    def call_ocr(self, image_path: str) -> List[Dict[str, Any]]:
        """OCR 通过视觉 API 实现。"""
        prompt = "请识别图像中的所有文字，返回 JSON 格式：[{\"text\": \"文字内容\", \"confidence\": 0.9, \"bbox\": [x1,y1,x2,y2]}]"
        result = self.call_vision(image_path, prompt)

        try:
            text = result['text']
            start = text.find('[')
            end = text.rfind(']') + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
        except Exception:
            pass

        return [{'text': result['text'], 'confidence': 0.5, 'bbox': None}]
