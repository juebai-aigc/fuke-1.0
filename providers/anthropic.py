"""Anthropic Claude API Provider。"""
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


class AnthropicProvider(ProviderBase):
    """Anthropic Claude API Provider。"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get('api_key') or os.environ.get('ANTHROPIC_API_KEY')
        self.base_url = config.get('base_url', 'https://api.anthropic.com/v1')
        self.models = config.get('models', {})

    def is_available(self) -> bool:
        """检查是否有 API key。"""
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        """构建请求头。"""
        return {
            'x-api-key': self.api_key,
            'anthropic-version': '2023-06-01',
            'Content-Type': 'application/json'
        }

    def _encode_image(self, image_path: str) -> str:
        """将图像编码为 base64。"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def call_vision(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用 Claude 视觉理解。"""
        if not self.is_available():
            raise ProviderError("Anthropic API key 未配置")

        if requests is None:
            raise ProviderError("requests 库未安装")

        model = self.models.get('vision', 'claude-3-5-sonnet-20241022')
        image_b64 = self._encode_image(image_path)

        payload = {
            'model': model,
            'max_tokens': 1000,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image',
                            'source': {
                                'type': 'base64',
                                'media_type': 'image/jpeg',
                                'data': image_b64
                            }
                        },
                        {
                            'type': 'text',
                            'text': prompt
                        }
                    ]
                }
            ]
        }

        try:
            response = requests.post(
                f'{self.base_url}/messages',
                headers=self._headers(),
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return {
                'success': True,
                'text': result['content'][0]['text'],
                'model': model,
                'usage': result.get('usage', {})
            }
        except Exception as e:
            raise ProviderError(f"Anthropic vision API 调用失败: {e}")

    def call_generation(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """Claude 不支持图像生成，抛出错误。"""
        raise ProviderError("Anthropic Claude 不支持图像生成，请使用其他 Provider")

    def call_ocr(self, image_path: str) -> List[Dict[str, Any]]:
        """OCR 通过 Claude 视觉实现。"""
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
