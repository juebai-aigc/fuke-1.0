# 交接文档

## 项目概述

Sklii 是一个视频复刻生产系统，支持：
- 视频分析（分镜、运镜、主体追踪）
- 身份关联与资产管理
- 人物分割与蒙版生成
- 本地合成与 API 生成
- 质量验收与局部返修
- 经验飞轮（可选）

## 新增功能：API Provider 系统

### 架构

```
用户配置 (config.json)
    ↓
ProviderRouter (core/router.py)
    ↓
├── OpenAIProvider (providers/openai.py)     - GPT-4V, DALL-E
├── AnthropicProvider (providers/anthropic.py) - Claude
├── RelayProvider (providers/relay.py)        - 中转站通用
└── LocalProvider (adapters/)                 - 本地模型兜底
```

### 配置方式

1. **复制配置模板**
   ```bash
   cp config.example.json config.json
   ```

2. **设置环境变量**（推荐）
   ```bash
   # Windows
   set OPENAI_API_KEY=sk-xxx
   set ANTHROPIC_API_KEY=sk-ant-xxx
   set RELAY_BASE_URL=https://your-relay.com
   set RELAY_API_KEY=sk-relay-xxx

   # Linux/Mac
   export OPENAI_API_KEY=sk-xxx
   export ANTHROPIC_API_KEY=sk-ant-xxx
   export RELAY_BASE_URL=https://your-relay.com
   export RELAY_API_KEY=sk-relay-xxx
   ```

3. **启用 Provider**
   编辑 `config.json`，将需要的 provider `enabled` 改为 `true`

### 安全特性

- API key 通过环境变量传递，不硬编码
- `config.json` 已加入 `.gitignore`
- 默认配置禁用所有 API，本地模型兜底
- 错误日志不暴露完整 key

### 使用示例

```python
from config import load_config
from core.router import ProviderRouter

# 加载配置
config = load_config('config.json')
router = ProviderRouter(config)

# 检查可用 Provider
print(router.list_available())  # ['openai', 'anthropic']

# 调用视觉理解
result = router.call_vision('frame.jpg', '描述这个画面')

# 调用图像生成
result = router.call_generation('ref.jpg', '生成新图像')

# 调用 OCR
result = router.call_ocr('subtitle.jpg')
```

## 文件结构

```
├── config.py              # 配置管理
├── config.example.json    # 配置模板
├── providers/
│   ├── __init__.py        # Provider 注册
│   ├── base.py            # 抽象基类
│   ├── openai.py          # OpenAI API
│   ├── anthropic.py       # Anthropic API
│   └── relay.py           # 中转站通用
├── core/
│   ├── __init__.py
│   └── router.py          # 路由和降级
├── adapters/              # 本地模型适配器
│   ├── __init__.py
│   ├── mediapipe.py
│   ├── midas.py
│   ├── paddleocr.py
│   ├── yolo.py
│   └── scrfd.py
├── device.py              # 硬件检测
├── models.py              # 模型注册表
├── select.py              # 自动模型选择
└── ... (其他模块)
```

## 依赖安装

```bash
# 基础依赖
pip install -r requirements.txt

# API 功能依赖
pip install -r requirements-api.txt
```

## 环境要求

- Python 3.8+
- FFmpeg/FFprobe
- OpenCV, NumPy
- (可选) PyAV, ONNX Runtime

## 开发注意事项

1. **API Key 安全**
   - 永远不要提交真实 API key 到 Git
   - 使用环境变量或本地配置文件
   - `config.json` 已在 `.gitignore` 中

2. **模型选择**
   - `device.py` 自动检测硬件能力
   - `select.py` 根据能力选择最优模型
   - 用户可通过配置覆盖

3. **错误处理**
   - API 调用失败自动降级到本地模型
   - 所有错误记录到日志，不暴露敏感信息

## 待办事项

- [ ] 集成 ProviderRouter 到 workflow.py
- [ ] 添加更多 Provider（Runway, Kling, Pika）
- [ ] 实现本地模型适配器的具体逻辑
- [ ] 添加 API 调用审计日志
- [ ] 性能优化和缓存机制

## 联系方式

如有问题，请提交 Issue 或联系维护者。
