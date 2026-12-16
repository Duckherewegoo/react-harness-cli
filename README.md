# react-harness-cli

[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![LangGraph 1.2+](https://img.shields.io/badge/LangGraph-1.2+-orange.svg)](https://langchain-ai.github.io/langgraph/)

一个基于 [LangGraph](https://langchain-ai.github.io/langgraph/) 的**带护栏 ReAct 智能体 CLI**：单 agent 执行循环 + 四道护栏（HITL / 上下文防线 / 内容审核 / 步数上限）+ MCP 工具接入。

______________________________________________________________________

## 🎯 项目定位与边界

本项目是一个**终端 CLI 形态的 ReAct 执行装置**：单 agent 循环 + 四道护栏（HITL / 上下文防线 / 内容审核 / 步数上限）+ MCP 工具接入。它不生成文章、不做评审循环，工具集（计算、CSV 分析、天气、文本摘要、关键词）均服务于「执行与可控」。四道护栏在「核心能力」中按 ①–④ 逐条展开。

**边界（明确不做）**

| 边界 | 说明 |
| --- | --- |
| 不做写作 | 不产出文章，不做评审 |
| 不做多智能体协作 | 图中只有一个 `agent` 节点，无 agent 间协作，不引入 agent 间通信 |
| 不做通用框架 | 个人学习 / 展示项目；不承诺 API 稳定、不发布 PyPI、不接受为兼容性而做的设计妥协 |
| 不是 Web 应用 | 纯终端交互：单次执行 + 交互式 REPL + HITL `y/N` 确认 |
| 不做真实生产部署 | `MemorySaver` 为内存版 checkpointer，重启即丢；生产需换 `SqliteSaver` / `PostgresSaver` |
| 没有 Mock 模式开关 | `agent_mcp/mock_server.py` 只是测试基础设施，CLI 运行时永远走 `real_server.py` |

______________________________________________________________________

## ↔️ 与 writer-critic-loop 对比

同作者另有一个写作类项目 [`writer-critic-loop`](https://github.com/Duckherewegoo/writer-critic-loop)。两者是**并列的独立项目**，不是上下游、不是底座关系：

| 维度 | `writer-critic-loop` | `react-harness-cli` |
|---|---|---|
| 交互形态 | **Gradio Web GUI**（浏览器内操作） | **终端 CLI**（单次执行 + 交互式 REPL） |
| 解决的问题 | 内容质量：写得好不好 | 执行安全：跑得安不安全 |
| 主要产出 | 文章 | 工具调用结果与分析 |
| 核心机制 | writer / critic 双角色评审循环 | 单 agent ReAct 循环 + 四道护栏 |
| 是否依赖对方 | 否 | 否 |

本项目可独立使用，**不依赖 `writer-critic-loop`，也不为它服务**。两者唯一的共同点是「都是 agent 类项目」，交互形态、解决问题、产出、机制均不同——形态差异（Web vs CLI）本身即完成区分，无需层级叙事。

______________________________________________________________________

## ✨ 核心能力

### 引擎

- **ReAct 循环** — `agent` 节点调 LLM、`tool_execution` 节点执行工具，循环至模型给出最终回答或达到 `max_steps`。
- **统一工具接入** — 本地工具（`calculator` / `csv_analyzer` / `get_weather`）与 MCP stdio 工具（`mcp_summarize` / `mcp_keyword_extract`）通过同一 `MCPClientProtocol` 分发，`tool_execution_node` 不区分工具来源。
- **真实数据源** — 计算走 `numexpr`，CSV 走 `pandas`，天气走 [open-meteo](https://open-meteo.com/)（免费、无需 API key），MCP 摘要为抽取式算法、关键词为词频排序。**无硬编码假数据。**

### 四道护栏

**① HITL（Human-in-the-Loop）**

危险工具执行前通过 LangGraph 原生 `interrupt()` 暂停，CLI 等待 `y/N`；拒绝时回填拒绝消息，模型基于拒绝重新规划，不退出会话。当前危险工具：`csv_analyzer`（读取任意本地路径，存在信息泄露风险）。

**② 上下文双层防线**

消息数超限时先做 LLM 摘要压缩（旧摘要并入新摘要，不递归累积），再用 `trim_messages` 硬截断兜底（单条超长、孤儿 `ToolMessage` 修复）。摘要失败降级为保留原文，不丢信息。

**③ 入口内容审核**

AC 自动机（未安装 `pyahocorasick` 时降级为纯 Python 子串匹配），词库通过 `SENSITIVE_WORDS_DIR` 配置；词库为空时回退内置最小词表，保证审核非空操作。词库回退的警告与配置要求见「注意事项与补充说明」。

**④ 步数上限**

`max_steps` 防止模型无限调用工具，超限时返回明确错误而非静默截断。

______________________________________________________________________

## 🏗️ 架构与项目结构

按目录树往下读，主线是：`src/main.py` 负责 CLI 入口、参数解析、依赖初始化与 HITL 恢复循环 → `core/` 承载 LangGraph 图（state 契约、节点函数、条件路由、LLM 工厂），其中 `agent` 节点调 LLM、`tool_execution` 节点执行工具，二者构成循环，终止条件为模型给出最终回答或达到 `max_steps` → `tools/` 与 `agent_mcp/` 分别提供本地工具和 MCP stdio 工具 → `utils/` 放不依赖 LangGraph 类型的横切纯函数。

```text
react-harness-cli/
├── src/
│   ├── main.py              # CLI 入口：参数解析、依赖初始化、HITL 恢复循环
│   ├── core/                # LangGraph 图：state 契约、节点函数、条件路由、LLM 工厂
│   │   ├── state.py
│   │   ├── nodes.py
│   │   ├── graph.py
│   │   └── llm.py
│   ├── agent_mcp/           # MCP 协议：真实 stdio 客户端与服务端
│   │   ├── client.py        # RealMCPClient：长连接、保留 inputSchema
│   │   ├── real_server.py   # FastMCP stdio 服务端（抽取式摘要 + 词频关键词）
│   │   └── mock_server.py   # stdio 测试服务端（echo/fake_weather，仅测试使用）
│   ├── tools/               # 本地工具：calculator / csv_analyzer / get_weather
│   └── utils/                # 横切：内容审核、上下文截断、上下文摘要
├── tests/                   # smoke / unit / integration / ab_test
├── .env.example
└── pyproject.toml
```

| 目录 | 职责 |
|---|---|
| `core/` | 图拓扑、节点逻辑、状态契约、LLM 构造。**所有依赖在此交汇，是审查重点。** |
| `agent_mcp/` | MCP stdio 客户端与服务端；客户端用后台事件循环线程保持长连接。mock_server.py 为测试专用 stdio 服务端，仅供 tests/integration/ 拉起。 |
| `tools/` | 本地工具，每个导出 `@tool` 与 JSON Schema |
| `utils/` | 纯函数，不依赖 LangGraph 类型，便于单测 |

______________________________________________________________________

## 🚀 快速启动

### 环境要求

- Python 3.11 – 3.13
- 可用的 OpenAI 兼容 LLM API（默认适配[硅基流动](https://siliconflow.cn/)）

### 1. 安装

```bash
pip install -e .
# 可选：AC 自动机加速 + 开发工具链
pip install -e ".[ac,dev]"
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

```env
# 必填
LLM_API_KEY=your_api_key_here
LLM_MODEL=Pro/zai-org/GLM-4.7

# 可选（有默认值）
LLM_BASE_URL=https://api.siliconflow.cn/v1
MAX_LOOP_STEPS=6
SENSITIVE_WORDS_DIR=vocab
```

### 3. 运行

安装后可用的命令：

```bash
# 单次执行
react-harness "分析一下 data.csv"

# 交互式 REPL
react-harness
```

或直接从源码运行（无需安装）：

```bash
python src/main.py "分析一下 data.csv"
python src/main.py
```

______________________________________________________________________

## ⚙️ 配置说明

| 变量 | 说明 | 默认值 | 必填 |
|---|---|---|---|
| `LLM_API_KEY` | LLM API 密钥（兼容旧名 `SILI_API_KEY`） | — | ✅ |
| `LLM_MODEL` | 模型标识符 | — | ✅ |
| `LLM_BASE_URL` | OpenAI 兼容接口地址（兼容旧名 `SILI_BASE_URL`） | `https://api.siliconflow.cn/v1` | ❌ |
| `MAX_LOOP_STEPS` | ReAct 最大推理步数 | `6` | ❌ |
| `SENSITIVE_WORDS_DIR` | 敏感词库目录（`*.txt`，每行一词） | `vocab` | ❌ |

______________________________________________________________________

## 💡 使用示例

**计算**：

```text
> 帮我算一下 23 * 45 + 128 / 4
[思考] 需要计算，调用 calculator
[工具] calculator(expression="23 * 45 + 128 / 4") → 计算结果：1067.0
[结果] 23 × 45 + 128 ÷ 4 = 1067.0
```

**CSV 分析**（触发 HITL，因为 `csv_analyzer` 可读任意路径）：

```text
> 分析一下 data.csv 的概览
[思考] 需要读取 CSV，调用 csv_analyzer
⚠️ 智能体请求调用危险工具：csv_analyzer
是否允许执行？(y/N): y
[工具] csv_analyzer(file_path="data.csv", operation="summary") → 统计概览
[结果] data.csv 共 1240 行、3 列，各列统计如下……
```

**拒绝危险工具**（模型重新规划，不退出）：

```text
> 分析一下 /etc/passwd.csv
⚠️ 智能体请求调用危险工具：csv_analyzer
是否允许执行？(y/N): n
❌ 已拒绝，智能体将基于拒绝重新规划。
[结果] 好的，不读取该文件。请提供可公开分析的 CSV 路径。
```

**MCP 摘要与关键词**：

```text
> 帮我总结这段话并提取关键词：<长文本>
[工具] mcp_summarize(text="...") → 摘要：……（原文 12 句，选取 3 句）
[工具] mcp_keyword_extract(text="...") → 提取关键词：数据分析, 销售, 季度……
```

______________________________________________________________________

## 🧪 测试

```bash
# 默认：smoke + unit + integration + ab_test（不跑网络）
pytest

# 只冒烟
pytest tests/smoke -q

# 覆盖率
pytest --cov=src --cov-report=term-missing

# 真实 LLM / 天气 API（需 .env 与网络）
pytest -m network
```

| 层 | 目标 |
|---|---|
| `smoke/` | 所有模块可 import、图可构建、三条核心路径端到端跑通 |
| `unit/` | 每个模块的边界条件，含 P0 回归（trim 不污染 state、summary 不累积、审核非空操作等） |
| `integration/` | 图拓扑五条路径、HITL 批准/拒绝、MCP stdio 协议链路、CLI 参数 |
| `ab_test/` | 两个变体在相同输入下的路由行为对比（prompt 工具集、HITL 开关、上下文策略） |

### 测试基础设施与 mock 边界

`tests/integration/test_mcp_protocol.py` 通过 `RealMCPClient` 拉起 `src/agent_mcp/mock_server.py`（stdio 子进程，提供 `echo` / `fake_weather` 两个纯假工具），验证 connect / list_tools / has_tool / call_tool / inputSchema 保留 / 长连接复用。`mock_server.py` 仅作为测试基础设施存在，不出现在生产路径；生产路径由 `real_server.py` 承担。

所有外部依赖（LLM / MCP / 网络）在 `tests/conftest.py` 中 mock；`src/` 中除 `agent_mcp/mock_server.py`（故意的测试服务端）外不含 mock。这与「核心能力」中"**无硬编码假数据**"并不冲突：假工具只存在于测试基础设施。

______________________________________________________________________

## 🔧 故障排查

**`ModuleNotFoundError: No module named 'core'`** — 原因：在错误目录下运行 `python src/main.py`，或未安装包。

```bash
# 方式一：在项目根目录，直接用源码
python src/main.py

# 方式二：安装后使用命令（任意目录）
pip install -e .
react-harness
```

**`AuthenticationError` / 401** — 原因：`LLM_API_KEY` 为空或失效。

```bash
grep LLM_API_KEY .env
```

**`ImportError: cannot import name 'FastMCP' from 'mcp.server.fastmcp'`** — 原因：`mcp` 装到了 2.x，v2 已将 `FastMCP` 重命名为 `MCPServer`。本项目锁定 `mcp>=1.0,<2.0`，出现此错误说明环境被手动升级。

```bash
pip install "mcp>=1.0,<2.0"
```

**上下文溢出 / `ContextLengthExceeded`** — 原因：单条消息过长或对话轮次过多。项目内置「摘要 + 截断」双层防线，若仍报错：

- 减小单次输入（如分段分析大 CSV）；
- 降低 `MAX_LOOP_STEPS`，减少工具调用轮次；
- 检查 `context_trimmer` 的单条消息上限 `MAX_CONTENT_CHARS`（默认 8000 字符）。

**MCP 服务端启动失败** — 原因：`real_server.py` 路径错误，或 `jieba` 未安装。

```bash
# 确认服务端脚本存在
ls src/agent_mcp/real_server.py

# 确认依赖
pip install -e .
```

**审核未拦截任何内容** — 原因：`SENSITIVE_WORDS_DIR` 未配置或为空，回退到内置最小词表（仅占位示例词），启动时会有警告。配置真实词库的命令与完整说明见「注意事项与补充说明」。

```bash
mkdir -p vocab
echo "真实敏感词" >> vocab/bad.txt
```

______________________________________________________________________

## ⚠️ 注意事项与补充说明

本章集中收纳散落各处的警告、解释与注释性说明，往下直接翻正文即可，不必在段落之间来回对照。

### 审核词库

- `SENSITIVE_WORDS_DIR` 不存在或为空时，审核回退到内置最小词表（仅占位示例词），启动时 `main.py` 会打印警告。**生产 / 演示前请配置真实词库**，否则审核只拦内置示例词。
- 配置方法即故障排查末尾的两条命令（`mkdir -p vocab`、`echo "真实敏感词" >> vocab/bad.txt`）；词库目录为 `*.txt`、每行一词，默认值 `vocab`。
- 回退机制的意义是"保证审核非空操作"，**不等于**已经完成了真实内容审核。

### 配置与运行口径

- `LLM_API_KEY` 兼容旧名 `SILI_API_KEY`，`LLM_BASE_URL` 兼容旧名 `SILI_BASE_URL`：旧名当前仍可用，属于兼容别名，不是已废弃配置。
- 两种入口：`pip install -e .` 后可用 `react-harness`（任意目录），或直接在项目根目录 `python src/main.py`（无需安装）。`react-harness` 命令来自可编辑安装。
- `MAX_LOOP_STEPS` 对应护栏的 `max_steps`；`context_trimmer` 的单条消息上限为 `MAX_CONTENT_CHARS`（默认 8000 字符）。
- 默认 `pytest` 不跑网络；`pytest -m network` 需要 `.env` 与网络，用于真实 LLM / 天气 API。
- 本项目锁定 `mcp>=1.0,<2.0`；`mcp` 2.x 把 `FastMCP` 重命名为 `MCPServer`，出现该 ImportError 说明环境被手动升级，处理命令见「故障排查」。
- `jieba` 未安装是「MCP 服务端启动失败」的排查项之一，安装依赖用 `pip install -e .`。

### 概念澄清（通用背景，用于防止误解）

以下为**通用概念背景**，只用于读懂 README 中的名词，**不作为本项目实现细节的清单**；具体实现以 `core/` 与前面各节的描述为准。

- **ReAct**：让模型在"推理—行动—观察"之间交替推进，模型给出下一步动作，工具执行后回填观察，再据此决定继续还是结束；循环打转通常靠 `max_steps` 之类的上限约束。对应「引擎」的 ReAct 循环与护栏 ④。
- **`interrupt()` 与 HITL**：在图中调用 `interrupt()` 会暂停执行并由 checkpointer 保存状态，等待外部输入后用 `Command` 恢复；恢复不是从暂停那一行逐行继续，而是重跑使用中断的整个节点。对应护栏 ① 与 `main.py` 的 HITL 恢复循环。
- **checkpointer 与短期记忆**：`MemorySaver` / `InMemorySaver` 是内存版，进程重启即丢，生产环境需持久化 checkpointer（如 `SqliteSaver` / `PostgresSaver`）；长对话超出上下文窗口的常见处理是修剪与摘要。对应护栏 ② 与定位中的"不做真实生产部署"。

### 阅读提示

- 定位里的"四道护栏"在「核心能力」按 ①–④ 展开；`core/` 被标注为"所有依赖在此交汇，是审查重点"。
- 「架构与项目结构」的读图提示只把目录树里已有的职责串成主线，不额外声明图拓扑细节；`utils/` 为纯函数，便于单测。
- 「测试」的"测试基础设施与 mock 边界"解释了为什么"无硬编码假数据"与 `mock_server.py` 的纯假工具可以同时成立。
- 「已废弃」收纳的是 README 中被明确否定、或按更明确口径裁决后不再适用的理解，不代表当前状态。

______________________________________________________________________

## 🗄️ 已废弃

本章集中 README 中前后不一致、按更明确口径裁决后不再适用的旧方，仅作澄清留痕，不代表当前状态。

- **"不做写作：内容生成由 `writer-critic-loop` 负责"的分工叙事**：与「与 writer-critic-loop 对比」中"并列的独立项目，不是上下游、不是底座关系；不依赖 `writer-critic-loop`，也不为它服务""无需层级叙事"冲突。按对比节的显式澄清为准，当前表述为"不做写作"，不与对方建立职责归属。
- **把 `agent_mcp/mock_server.py` 当作可切换的 Mock 模式或生产路径**：它只是测试基础设施，仅供 `tests/integration/` 拉起；CLI 运行时永远走 `real_server.py`，不存在「Mock 模式开关」。
- **把 `MemorySaver` 当作生产可用的 checkpointer**：内存版重启即丢，生产需换 `SqliteSaver` / `PostgresSaver`；本项目明确不做真实生产部署。
- **把审核词库的回退机制当作完整审核**：未配置或为空时只拦内置最小词表的占位示例词，不能视为已具备真实词库。
- **手动升级到 `mcp` 2.x 的环境**：本项目锁定 `mcp>=1.0,<2.0`，v2 已将 `FastMCP` 重命名为 `MCPServer`。

______________________________________________________________________

## 📄 License

GNU General Public License v3.0 or later。详见 [`LICENSE`](LICENSE)。

本软件按「原样」提供，无任何明示或暗示担保。

______________________________________________________________________

## 🔗 相关链接

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [Model Context Protocol 规范](https://modelcontextprotocol.io/)
- [open-meteo 天气 API](https://open-meteo.com/)
- [硅基流动 SiliconFlow](https://siliconflow.cn/)
- [writer-critic-loop](https://github.com/Duckherewegoo/writer-critic-loop)

______________________________________________________________________

Made with ❤️ by DakeGinger
