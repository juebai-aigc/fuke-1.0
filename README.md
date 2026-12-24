# Sklii 视频复刻生产系统

Sklii 把一条参考视频当作**镜头与动作蓝图**：先分析原片的镜头时间轴、运镜、主体轨迹与身份、空间与互动关系，再只替换你明确指定的对象，其余默认锁定，并通过验收与局部返修把成片误差压到可定位、可解释、可修复。

> 目标不是"整段重生成"，而是**确定性约束引擎 + 生成模型 + 独立验收引擎**的协作：能用数学和规则控制的部分交给代码，必须由 AI 生成的部分才交给模型。

## 当前状态

| 能力 | 模块 | 状态 |
|---|---|---|
| 视频解析、切镜、原始 PTS 时间轴 | `video.py` | 已实现 |
| 台词排程（时长锁定、显式跨镜补读） | `timeline.py` | 已实现 |
| 运镜估计（光流 + RANSAC 相似变换） | `motion.py` | 已实现 |
| 主体标注 / 自动检测 / 轨迹 | `subjects.py` `detect.py` | 已实现（自动结果需复核） |
| 跨镜头身份档案与人工关联 | `identity.py` | 已实现 |
| 主体运动与整体画面运动分离 | `motion.py` | 已实现 |
| 遮挡 / 接触候选与人工确认 | `relations.py` | 已实现 |
| 人物 / 服装 / 场景 / 道具资产库 | `assets.py` | 已实现 |
| 替换授权与锁定规则、逐镜任务编排 | `production.py` | 已实现 |
| 人物分割与逐帧蒙版（PP-HumanSeg / GrabCut） | `person_masks.py` | 已实现 |
| 逐镜执行、断点恢复、逐镜缓存、局部返修 | `executor.py` | 已实现（本地蒙版合成） |
| 成片验收（时间轴 / 画面 / 运镜 / 位置） | `audit.py` | 已实现 |
| 线性回归与误差分析（斜率 / RMSE / R² / 异常帧） | `regression.py` | 已实现 |
| 多视觉模型并行观察与共识 | `vision_agents.py` | 已实现（配置驱动） |
| 统一工作流编排、经验飞轮 | `workflow.py` `experience.py` | 已实现（飞轮默认关闭） |
| 结构化条件提取（供生成模型使用） | `conditions.py` | 已实现并接入工作流 |
| 硬件检测与自适应模型选择 | `device.py` `models.py` `select.py` | 已实现 |
| API Provider 路由与降级 | `providers/` `core/router.py` `config.py` | 已实现（需自备 key） |
| 本地模型适配器 | `adapters/` | 框架已建立 |
| 真实图生视频 / 图像编辑模型联调 | — | **未打通** |
| 配音、口型同步、音轨对齐 | — | **未实现** |

**老实说**：当前是一个"高质量分析 + 本地蒙版替换合成 + 验收返修"系统，真正接入外部生成模型之前，还不能凭空生成人物或场景。

## 架构

```text
用户需求 + 参考视频 + 目标素材
              │
              ▼
       视频分析（video / motion / subjects / identity / relations）
              │
              ▼
       资产与约束（assets / production）——默认全部锁定，只改授权对象
              │
              ▼
       统一编排（workflow）
         ├── 经验检索（experience，按模块独立开关，默认关闭）
         ├── 人物分割（person_masks）
         ├── 结构化条件（conditions）
         └── 生成适配（generators / providers / adapters）
              │
              ▼
       逐镜执行（executor）——逐镜缓存、断点恢复、局部返修
              │
              ▼
       独立验收（audit / regression）
              │
        ┌─────┴─────┐
        ▼           ▼
      合格导出    局部返修 → 重新验收（轮次上限保护）
```

## 快速开始

环境要求：Python 3.8+、FFmpeg / FFprobe 在 PATH 中、`opencv-python-headless`、`numpy`（可选 PyAV、onnxruntime 用于精确合成与神经网络分割）。

```powershell
python -m pip install -r requirements.txt
python fuke.py --check-env
```

输出 `"status": "ready"` 表示可开工；缺项会列出具体缺哪个依赖。

## 主要命令

### 1. 分析与规划（`fuke.py`）

```powershell
# 分析参考视频：切镜 + 运镜 + 自动主体 + 视觉验收缩略图
python fuke.py --analyze-video 参考.mp4 --motion --visual-check --frames-dir frames --output analysis.json

# 建立身份档案，列出待确认轨道
python fuke.py --identities-from analysis.json

# 生成逐镜生产任务（默认锁定所有对象，只替换 brief 中授权的部分）
python fuke.py --plan-from analysis.json --brief brief.json

# 按计划执行逐镜合成（可带局部返修轮次）
python fuke.py --execute-plan plan.json --execute-output 成片.mp4 --execute-state state.json --repair-rounds 2

# 成片验收，输出差异与返修队列
python fuke.py --audit-plan plan.json --candidate-video 成片.mp4
```

### 2. 全流程编排（`workflow.py`）

```powershell
python workflow.py config.json --project work
```

`config.json` 主要字段（路径相对当前工作目录）：

| 字段 | 说明 |
|---|---|
| `source` | 参考视频路径 |
| `subjects` / `identity_links` | 可选，人工标注 / 身份关联 |
| `brief` | 资产与替换清单，格式同 `--brief` |
| `modules` | 按 `person` / `scene` 分别配置经验策略：`experience`（`off` / `suggest` / `auto`）、`record_experience`、`strategies`、`force` |
| `model` | 可选，人物分割 ONNX 模型路径（不传则回退 GrabCut） |
| `repair_rounds` | 局部返修轮次，默认 0 |
| `threshold` | 切镜阈值，默认 10 |

产物保存在项目目录：`plan.json`、`routes.json`、`conditions.json`、候选成片与 `audit.json`、`receipt.json`，以及本地经验库 `experience-v1.sqlite3`。

### 3. 经验飞轮（可选）

经验默认关闭，由 `modules.<person|scene>` 独立控制：

- `off`：不检索历史
- `suggest`：检索相似镜头案例，但不自动采用
- `auto`：在本次允许的策略中采用已验证历史方案
- `force`：直接指定本次策略（不查经验）
- `record_experience`：是否记录本次人工评价

优先级：**本次明确要求 > 不可违反的约束 > 当前素材证据 > 已验证历史经验 > 默认策略**。

## API Provider 与安全

生成与理解能力支持三种来源，按需启用：

- **官网 API**：OpenAI、Anthropic，无需填写 base_url
- **中转站**：OpenAI 兼容格式，自定义 base_url
- **本地模型**：`adapters/` 下的轻量模型兜底

```powershell
cp config.example.json config.json
# 按需将对应 provider 的 enabled 改为 true
set OPENAI_API_KEY=sk-xxx
set ANTHROPIC_API_KEY=sk-ant-xxx
set RELAY_BASE_URL=https://your-relay.example/v1
set RELAY_API_KEY=...
```

安全约定：
- API key 只从环境变量读取，不写入代码或仓库
- `config.json`、`.env`、`*.local.json` 已在 `.gitignore`
- 默认配置禁用所有 API，本地模型兜底；调用失败自动降级
- 错误日志不输出完整密钥

## 硬件自适应模型选择

`device.py` 检测 GPU 显存、内存、CPU 核数并评级（low / medium / high），`select.py` 按等级为姿态、深度、OCR、检测、分割、人脸、图像理解选择合适模型，可在配置中覆盖为固定模型。低配电脑可只用 CPU 轻量模型（MediaPipe、PaddleOCR、SCRFD、YOLOv8n 等，内存占用约 1.5GB 内）。

## 目录结构

```text
fuke.py              CLI 主入口（分析 / 规划 / 执行 / 验收）
workflow.py          统一工作流编排入口
video.py             视频解析与切镜
timeline.py          台词排程
motion.py            运镜与主体运动分离
subjects.py detect.py identity.py relations.py  主体、身份、互动
assets.py production.py  资产库与逐镜任务
person_masks.py      人物分割与逐帧蒙版
executor.py          逐镜执行、缓存、断点恢复、局部返修
audit.py regression.py   成片验收与误差回归
conditions.py        结构化条件提取
generators.py        生成适配层（委托执行器 / 外部 Provider）
experience.py        经验飞轮（SQLite）
vision_agents.py     多视觉模型并行观察
device.py models.py select.py  硬件检测与模型选择
config.py core/ providers/     配置与 API 路由
adapters/            本地模型适配器
.trae/skills/fuke-video/SKILL.md  项目级工作流 Skill
HANDOVER.md          交接文档
```

## 已知限制

- 尚未接入真实图生视频 / 图像编辑模型，无法仅凭一张人物参考图生成整条替换视频
- 自动主体检测、身份关联、遮挡与接触判定在复杂素材上需要人工复核
- 人物分割逐帧独立计算，复杂画面存在边缘闪烁风险；多人重叠时转人工复核
- 音视频链路当前以无声视频为主，配音与口型未实现
- 所有阈值（切镜、验收、经验采用）为工程初值，尚未经大规模真实素材校准

## 开发与交接

- 仓库：`https://github.com/juebai-aigc/fuke-1.0`（公开）
- 主线：`main`；集成分支：`develop`；功能支线：`feature/*`
- 换机器后：安装 Python 3.12 与 FFmpeg → `pip install -r requirements.txt` → `python fuke.py --check-env` → 配好 Git 身份即可继续开发
- 详细交接见 [HANDOVER.md](HANDOVER.md) 与 [开发交接报告.md](开发交接报告.md)
