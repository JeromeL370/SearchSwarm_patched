# SearchSwarm Harness — 运行指南

## 项目简介

本项目基于 SearchSwarm 框架，实现并改进了面向 DeepSearch（深度搜索）场景的 ReAct 风格多智能体推理系统。框架采用**主智能体（Main Agent）— 子智能体（Sub-Agent）**的单层委托架构：

- **Main Agent** 负责分析问题、规划搜索策略、将可并行的子任务委派给 Sub-Agent，并最终聚合证据给出答案。Main Agent 自身也具备搜索（Search）、网页访问（Visit）、Google Scholar 学术检索和 Python 代码执行等工具。
- **Sub-Agent** 在独立的上下文中执行 Main Agent 委派的研究子任务，拥有与 Main Agent 基本相同的工具集，完成后返回带引用的报告。

本仓库包含三个版本，依次递进：

| 目录 | 版本 | 说明 |
|------|------|------|
| `harness/` | 原始版本 | Single Agent 基线 + 原始 Swarm（Sub-Agent 并行执行，固定预算，无中途控制） |
| `harness_prune/` | Prune 版本 | 基于 Pruning Judge 的保守剪枝 + 未使用预算回收 + 后续预算递减 |
| `harness_dynamic/` | Dynamic 版本 | 基于 Branch Judge 的阶段性探针-追加机制（"默认停止，有正面证据才追加"） |

---

## 仓库结构

```
SearchSwarm_patched/
├── report.tex                  # LaTeX 研究报告（参考文档，不参与提交）
├── figures/                    # 报告中的图表
├── README_zh.md                # 本文件
│
├── harness/                    # 原始版本
│   ├── .env.single / .env.swarm
│   ├── run_react_infer.sh / deploy_model.sh
│   ├── run_multi_react.py      # 主入口
│   ├── react_agent.py          # Main Agent ReAct 循环
│   ├── tool_search.py          # Web 搜索（Serper API）
│   ├── tool_visit.py           # 网页阅读（Jina API）
│   ├── tool_scholar.py         # Google Scholar 检索
│   ├── tool_python.py          # 沙盒 Python 执行
│   ├── tool_sub_agent.py       # Sub-Agent 调度
│   ├── llm_client.py           # LLM 客户端
│   ├── prompt.py               # System Prompt 与工具 Schema
│   ├── main_checkpoint.py      # 断点续跑
│   ├── llm_judge.py            # LLM-as-Judge 评测
│   ├── judge_prompt.py         # Judge Prompt 模板
│   ├── hermes_w_py_parser.py   # 工具调用解析器
│   ├── eval_data/              # 评测数据（内置示例格式）
│   ├── analysis_pipeline/      # 分析管道
│   │   ├── configs/            # 分析配置文件（含语义相似度 variant）
│   │   ├── models/             # 语义相似度模型存放位置
│   │   ├── outputs/            # 分析产物
│   │   ├── run_analysis.py     # 分析入口
│   │   └── output_guide.md     # 输出文件阅读指南
│   ├── log/ / results/
│
├── harness_prune/              # Prune 版本
│   ├── .env.prune / .env.swarm
│   ├── PRUNING_DESIGN.md       # 剪枝设计文档
│   ├── RUN_PRUNING_CN.md       # 运行说明（中文）
│   ├── RUN_JUDGE_ANALYSIS_CN.md # 评测与分析说明（中文）
│   ├── tool_sub_agent.py       # 含 Pruning Judge + 顺序执行 + 预算递减
│   ├── react_agent.py          # 含预算回收逻辑
│   └── (其余与 harness/ 对应)
│
└── harness_dynamic/             # Dynamic 版本
    ├── .env.dynamic
    ├── tool_sub_agent.py       # 含 Branch Judge + 暂停/恢复机制
    ├── react_agent.py          # 含动态预算管理
    └── (其余与 harness/ 对应)
```

### 核心代码文件说明

| 文件 | 说明 |
|------|------|
| `run_multi_react.py` | 程序入口。从 `.env` 读取配置，遍历数据集并行执行每个问题的 rollouts |
| `react_agent.py` | Main Agent 的 ReAct 循环。管理 LLM 调用、工具调用、context window 预算和强制回答逻辑 |
| `tool_sub_agent.py` | **三个版本差异最大的文件**。实现 `call_sub_agent` 工具，负责 Sub-Agent 的创建、调度、预算分配和中止控制 |
| `llm_client.py` | 统一的 LLM 客户端，支持 API 模式和 local vLLM 模式 |
| `prompt.py` | Main Agent 和 Sub-Agent 的 System Prompt 以及工具 JSON Schema |
| `llm_judge.py` | LLM-as-Judge 评测：使用 Judge 模型对比预测答案和标准答案 |
| `judge_prompt.py` | 不同评测集（BrowseComp、GAIA、xBench-DeepSearch 等）的 Judge Prompt |
| `analysis_pipeline/run_analysis.py` | 分析管道：对比两组实验结果，生成统计报告、逐题对比 CSV 和 case 分析 |

---

## 一、原始版本（harness/）

### 版本说明

- **Single Agent**（`.env.single`，`ENABLE_SUB_AGENT=0`）：纯 ReAct Agent，无 Sub-Agent 委派。
- **Original Swarm**（`.env.swarm`，`ENABLE_SUB_AGENT=1`）：Main Agent 通过 `call_sub_agent` 工具一次性批量委派多个子任务，所有 Sub-Agent **并行执行**，各自拥有固定调用预算，无中途控制或预算回收。

### 1.1 配置环境

```bash
cd harness/
pip install -r requirements.txt

# 编辑配置文件填入 API Key
# Single Agent → .env.single
# Swarm       → .env.swarm
```

关键配置项（以 `.env.swarm` 为例）：

```env
# 模型与 API
MODEL_MODE=api                           # api 或 local
MODEL_PATH=deepseek-v4-flash
API_BASE_URL=https://api.deepseek.com
API_KEY=your_api_key_here

# 数据与输出
DATASET=eval_data/xbench/deepsearch_2505_50.jsonl
OUTPUT_PATH=./results
EXPERIMENT_NAME=deepsearch_2505_50_swarm

# 采样与并发
ROLLOUT_COUNT=1
MAX_WORKERS=1
TEMPERATURE=0.85
TOP_P=0.95
PRESENCE_PENALTY=1.1

# Main Agent 预算
MAX_LLM_CALL_PER_RUN=25
MAX_CONTEXT_TOKENS=65536
MAX_GENERATION_TOKENS=8192
RUN_TIMEOUT_MINUTES=300

# 工具
SEARCH_MODE=multi            # multi: 批量查询; single: 单条查询
TOOL_TYPE=four               # four: search+visit+scholar+python; two: search+visit
SEARCH_NUM_RESULTS=5
SERPER_API_KEY=your_serper_key
JINA_API_KEY=your_jina_key
SUMMARY_MODEL_NAME=deepseek-v4-flash

# Sub-Agent（Swarm 模式）
ENABLE_SUB_AGENT=1
SUB_AGENT_MODE=api
SUB_AGENT_MODEL=deepseek-v4-flash
SUB_AGENT_MAX_LLM_CALLS=16
SUB_AGENT_MAX_CONTEXT_TOKENS=65536
SUB_AGENT_MAX_GENERATION_TOKENS=8192
SUB_AGENT_TIMEOUT_MINUTES=120
SUB_AGENT_TEMPERATURE=0.85

# Judge 模型
JUDGE_MODEL_MODE=api
JUDGE_MODEL_NAME=deepseek-v4-flash
```

> **注意**：若使用 `MODEL_MODE=local`，需先运行 `bash deploy_model.sh` 在 6001–6008 端口启动 8 个本地 vLLM 服务。

### 1.2 运行推理（Inference）

```bash
cd harness/

# Single Agent
ENV_FILE=.env.single bash run_react_infer.sh

# Original Swarm
ENV_FILE=.env.swarm bash run_react_infer.sh
```

输出目录：`results/<MODEL_PATH>_<EXPERIMENT_NAME>/`

- `iter1/iter1.jsonl` — 主推理结果（含问题、预测答案、完整 message 轨迹）
- `subagent_trajectories.jsonl` — Sub-Agent 轨迹（仅 Swarm 模式）

### 1.3 LLM Judge 评测

```bash
cd harness/

# Swarm 结果判分
ENV_FILE=.env.swarm python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm \
  --max_workers 16 \
  --skip_statistics

# Single Agent 结果判分
ENV_FILE=.env.single python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_single \
  --max_workers 16 \
  --skip_statistics

# 如需强制重算，追加 --recalculate
```

判分后在 `iter1/` 下生成 `iter1_scored.jsonl` 和 `iter1_judge_results.jsonl`。

### 1.4 分析管道（Analysis）

分析管道接受 JSON 配置文件，读取已判分的结果目录（只读），产出报告到 `analysis_pipeline/outputs/`。

#### 词面分析（默认，无需额外模型）

```bash
cd harness/

# 比较 Single Agent 和 Swarm（仅使用词面 Jaccard 指标）
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/single_vs_swarm.example.json
```

#### 语义相似度分析

启用语义相似度后，管道会额外计算 sub-agent brief/query 与原题之间的语义相似度、sub-agent 之间的 query 语义相似度等指标（在这些字段名中带 `_semantic_similarity` 后缀），与词面 Jaccard 并行输出。

**所需模型**：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（多语言 MiniLM，通过 HuggingFace `transformers` 加载，使用 mean pooling）。

模型获取方式有两种：

1. **自动下载**（首次运行时）：设置 `"local_files_only": false`，脚本通过 `transformers` 自动从 HuggingFace Hub 拉取。
2. **本地放置**（离线 / 无网络）：预先将模型下载到 `harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2/`，然后设置 `"local_files_only": true`。

```bash
cd harness/

# 使用语义相似度配置（自动下载模型）
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/single_vs_swarm.semantic.example.json
```

> 若模型加载失败且配置中 `"fail_on_unavailable": false`（默认），管道会优雅降级为词面 Jaccard 指标，不会中断运行。

**配置文件中的语义相似度设置**：

```json
"semantic_similarity": {
  "enabled": true,
  "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "device": "auto",
  "local_files_only": false,
  "batch_size": 16,
  "fail_on_unavailable": false
}
```

或使用本地路径（如已下载到 `analysis_pipeline/models/` 下）：

```json
"semantic_similarity": {
  "enabled": true,
  "model": "./analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2",
  "device": "auto",
  "local_files_only": true,
  "batch_size": 16,
  "fail_on_unavailable": false
}
```

**分析输出**位于 `analysis_pipeline/outputs/<analysis_name>/`：

| 文件 | 说明 |
|------|------|
| `report.md` | 综合对比报告（正确率、调用量、重复劳动、聚合错误候选等） |
| `tables/aligned_items.csv` | 逐题对比大表 |
| `tables/method_pair_outcomes.csv` | 结果四象限（both_correct / baseline_correct_candidate_wrong / ...） |
| `tables/tool_use_summary.csv` | 按 run/scope 拆分的工具调用统计 |
| `tables/redundancy_by_item.csv` | Sub-Agent 重复劳动指标（URL/domain/query Jaccard + 语义相似度） |
| `tables/delegation_diagnostics.csv` | 委派行为诊断（over/under delegation + budget_failure） |
| `tables/aggregation_candidates.csv` | 聚合错误候选（启发式筛出） |
| `tables/subagent_redundancy_details.csv` | 逐 Sub-Agent 冗余明细 |
| `cases/` | 人工可读的典型 case 文件 |

详细输出说明见 `analysis_pipeline/output_guide.md`。

---

## 二、Prune 版本（harness_prune/）

### 版本说明

Prune 版本在保留原始 Swarm 委派行为的基础上，引入三种机制：

1. **Pruning Judge 周期性剪枝**：在 Sub-Agent 运行期间，首次 3 次调用后、之后每 2 次调用触发一次 Judge 检查。Judge 审视中间轨迹，输出 `KEEP`（继续）/ `PRUNE`（剪枝）/ `UNCERTAIN`（不确定→继续）。仅当 `decision=PRUNE` 且 `confidence ≥ 0.8` 时实际终止。
2. **未使用预算回收**：被剪枝 Sub-Agent 的剩余调用次数加回 Main Agent。
3. **后续预算递减**：若 Sub-Agent 以 `pruned`、`max_calls` 或 `error` 终止，后续 Sub-Agent 预算减 1（下限 4 次）。

此外，执行方式从**并行**改为**顺序**，使前序结果可影响后续预算分配。

### 2.1 配置环境

```bash
cd harness_prune/
pip install -r requirements.txt
```

编辑 `.env.prune`，基础配置与原始版本相同，新增以下 Prune 专属项：

```env
# 剪枝与预算回收
SUB_AGENT_PRUNE_ENABLE=1
SUB_AGENT_PRUNE_JUDGE_ENABLE=1
SUB_AGENT_RETURN_UNUSED_BUDGET=1

# Pruning Judge 检查频率
SUB_AGENT_PRUNE_CHECK_AFTER_CALLS=3       # 首次检查：3 次调用后
SUB_AGENT_PRUNE_CHECK_INTERVAL=2          # 之后每 2 次调用检查一次
SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD=0.8  # 剪枝置信度阈值
SUB_AGENT_PRUNE_JUDGE_MAX_TOKENS=1024
SUB_AGENT_PRUNE_RECENT_MESSAGES=8

# 后续预算递减
SUB_AGENT_BUDGET_DECAY_ON_BAD_STATUS=1
SUB_AGENT_BUDGET_DECAY_AMOUNT=1
SUB_AGENT_MIN_LLM_CALLS=4
```

### 2.2 运行推理

```bash
cd harness_prune/

# Prune 模式
ENV_FILE=.env.prune bash run_react_infer.sh

# 对照：关闭剪枝
# 编辑 .env.prune 设 SUB_AGENT_PRUNE_ENABLE=0，再运行
ENV_FILE=.env.prune bash run_react_infer.sh

# 对照：原始 Swarm
ENV_FILE=.env.swarm bash run_react_infer.sh
```

`subagent_trajectories.jsonl` 新增字段：

```json
{
  "status": "pruned",
  "budget_credit": 12,
  "prune_reason": "...",
  "prune_confidence": 0.85,
  "prune_judge_calls": 1
}
```

### 2.3 LLM Judge 评测

```bash
cd harness_prune/

ENV_FILE=.env.prune python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm_prune_v2 \
  --max_workers 16 \
  --skip_statistics
```

### 2.4 分析管道

#### 词面分析

```bash
cd harness_prune/

# Swarm vs Prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_prune.example.json

# Single vs Prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/single_vs_prune.example.json
```

#### 语义相似度分析

Prune 版本的语义配置中，模型路径引用 `harness/` 下的本地副本（避免重复下载）：

```bash
cd harness_prune/

# Swarm vs Prune（语义相似度）
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_prune.semantic.example.json
```

> 语义模型同样使用 `paraphrase-multilingual-MiniLM-L12-v2`，可预先下载到 `harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2/`，然后配置文件设 `"local_files_only": true`。Prune 版配置文件中的路径写为 `"../harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"`。

分析输出位置和结构同原始版本。Prune 版分析额外识别 `subagent_pruned`、`subagent_total_budget_credit`、`subagent_prune_reason` 等字段。

---

## 三、Dynamic 版本（harness_dynamic/）

### 版本说明

Dynamic 版本（论文中的 Branch 版本）对预算策略进行了根本性反转：**"默认停止，有正面证据才追加"**。每个 Sub-Agent 不再一次性获得完整预算，而是分阶段运行：

1. **探针阶段（Probe）**：Sub-Agent 以探针预算（`BRANCH_PROBE_BUDGET`，默认 5 次）启动。预算耗尽后暂停并保留中间消息状态，不强制回答。
2. **Branch Judge 三分支评判**：探针预算耗尽后，Judge 审视轨迹，给出三元决策：
   - **PROMISING**：已发现有效线索 → 追加预算（`BRANCH_ADDITIONAL_BUDGET`，默认 3 次），Sub-Agent 从暂停状态恢复继续运行。之后可再次进入探针→评判循环。
   - **SOLVED**：已收集足够证据 → 立即停止，未使用的总预算配额回收给 Main Agent。
   - **PRUNE**：无新证据或偏离任务 → 立即剪枝。
3. **硬上限保护**：每条分支总预算不超过 `BRANCH_MAX_TOTAL_BUDGET`（默认 16 次）。

### 3.1 配置环境

```bash
cd harness_dynamic/
pip install -r requirements.txt
```

编辑 `.env.dynamic`，基础配置与原始版本相同，新增以下 Branch 专属项：

```env
# Branch staging — 阶段性探针 + 分支评判
BRANCH_PROBE_BUDGET=5                    # 探针阶段预算（初始调用次数）
BRANCH_ADDITIONAL_BUDGET=3               # PROMISING 时每次追加的调用次数
BRANCH_MAX_TOTAL_BUDGET=16               # 单分支总预算硬上限
BRANCH_JUDGE_ENABLE=1                    # 是否启用 Branch Judge
BRANCH_JUDGE_MODEL_NAME=deepseek-v4-flash
BRANCH_JUDGE_MAX_TOKENS=4096
BRANCH_JUDGE_JSON_RETRY=1               # JSON 解析失败时重试
```

### 3.2 运行推理

```bash
cd harness_dynamic/

# Dynamic Branch 模式
ENV_FILE=.env.dynamic bash run_react_infer.sh

# 对照：关闭 Branch Judge（每分支使用 BRANCH_MAX_TOTAL_BUDGET 作为固定预算）
# 编辑 .env.dynamic 设 BRANCH_JUDGE_ENABLE=0，再运行
ENV_FILE=.env.dynamic bash run_react_infer.sh
```

### 3.3 LLM Judge 评测

```bash
cd harness_dynamic/

ENV_FILE=.env.dynamic python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm_dynamic \
  --max_workers 16 \
  --skip_statistics
```

### 3.4 分析管道

#### 词面分析

```bash
cd harness_dynamic/

# Swarm vs Dynamic
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_dynamic.json

# Prune vs Dynamic
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/prune_vs_dynamic.json
```

#### 语义相似度分析

```bash
cd harness_dynamic/

# Swarm vs Dynamic（语义相似度）
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_dynamic.semantic.json

# Prune vs Dynamic（语义相似度）
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/prune_vs_dynamic.semantic.json
```

> Dynamic 版的语义配置文件将模型路径设为 `"../../../harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"`（相对于 `harness_dynamic/` 运行目录），指向 `harness/` 下已下载的模型副本。

---

## 依赖环境

- Python 3.10+
- 外部 API 密钥：
  - DeepSeek API（或兼容的 OpenAI 格式 API）— 主模型与 Judge 模型
  - Serper API — Web 搜索与 Google Scholar 检索
  - Jina API — 网页内容阅读
- 可选：本地 vLLM 推理（当 `MODEL_MODE=local` 时）
- 可选语义分析模型：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（~420MB），用于分析管道的语义相似度指标

Python 依赖（`requirements.txt`）：

```
json5, numpy, openai, qwen-agent, requests, scipy, tiktoken, tqdm, transformers, urllib3, vllm
```

---

## 语义相似度模型准备

分析管道可选的语义相似度功能依赖 `paraphrase-multilingual-MiniLM-L12-v2`（多语言，~420MB）。准备方式：

```bash
# 方式一：自动下载（首次运行时从 HuggingFace 拉取）
# 配置文件设 "local_files_only": false

# 方式二：预下载到本地（推荐，避免重复下载）
cd harness/
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
                  local_dir='analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2')
"

# 然后在各配置文件中使用本地路径：
#   harness/           → "./analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"
#   harness_prune/     → "../harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"
#   harness_dynamic/   → "../../../harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"
```
