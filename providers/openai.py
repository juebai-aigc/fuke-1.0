"""OpenAI API Provider（GPT-4V, DALL-E）。"""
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


class OpenAIProvider(ProviderBase):
    """OpenAI API Provider。"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get('api_key') or os.environ.get('OPENAI_API_KEY')
        self.base_url = config.get('base_url', 'https://api.openai.com/v1')
        self.models = config.get('models', {})

    def is_available(self) -> bool:
        """检查是否有 API key。"""
        return bool(self.api_key)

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
        """调用 GPT-4V 视觉理解。"""
        if not self.is_available():
            raise ProviderError("OpenAI API key 未配置")

        if requests is None:
            raise ProviderError("requests 库未安装")

        model = self.models.get('vision', 'gpt-4o')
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
            raise ProviderError(f"OpenAI vision API 调用失败: {e}")

    def call_generation(self, image_path: str, prompt: str) -> Dict[str, Any]:
        """调用 DALL-E 图像生成。"""
        if not self.is_available():
            raise ProviderError("OpenAI API key 未配置")

        if requests is None:
            raise ProviderError("requests 库未安装")

        model = self.models.get('generation', 'dall-e-3')

        # DALL-E 不支持图像输入，只支持文本生成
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
            raise ProviderError(f"OpenAI generation API 调用失败: {e}")

    def call_ocr(self, image_path: str) -> List[Dict[str, Any]]:
        """OCR 通过 GPT-4V 实现。"""
        prompt = "请识别图像中的所有文字，返回 JSON 格式：[{\"text\": \"文字内容\", \"confidence\": 0.9, \"bbox\": [x1,y1,x2,y2]}]"
        result = self.call_vision(image_path, prompt)

        # 解析返回的 JSON
        try:
            text = result['text']
            # 尝试提取 JSON 部分
            start = text.find('[')
            end = text.rfind(']') + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
        except Exception:
            pass

        return [{'text': result['text'], 'confidence': 0.5, 'bbox': None}]
