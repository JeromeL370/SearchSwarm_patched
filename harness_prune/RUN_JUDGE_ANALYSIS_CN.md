# harness_prune 判分与分析说明

本文档用于 prune 实验跑完之后的后处理。

## 1. llm_judge.py 是否还是原版？是否适用？

是的，`harness_prune/llm_judge.py` 和原 `harness/llm_judge.py` 当前一致，`judge_prompt.py` 也一致。

它仍然适用于 prune 版本，因为最终判分只依赖每条样本中的：

- `question`
- `answer`
- `prediction`
- `messages` 中的最终回答

prune 新增的字段，例如：

- `subagent_trajectories.jsonl`
- `status=pruned`
- `budget_credit`
- `prune_reason`

不会破坏原有 judge 脚本。它们主要用于后续行为分析，不用于最终答案正确性判分。

## 2. 先给 prune 结果判分

你的 prune 结果目录类似：

```text
SearchSwarm/harness_prune/results/deepseek-v4-flash_deepsearch_2505_50_swarm_prune/
```

其中当前有：

```text
iter1/iter1.jsonl
subagent_trajectories.jsonl
```

但如果还没有：

```text
iter1/iter1_scored.jsonl
iter1/iter1_judge_results.jsonl
```

就需要先运行 judge。

WSL 命令：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
ENV_FILE=.env.prune python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm_prune \
  --max_workers 16 \
  --skip_statistics
```

说明：

- `ENV_FILE=.env.prune` 会让 judge 读取你的 API 配置和 `JUDGE_MODEL_MODE/JUDGE_MODEL_NAME`。
- 结果目录名包含 `deepsearch`，所以脚本会自动使用 xBench DeepSearch 的 judge prompt。
- `--skip_statistics` 是为了避免额外 tokenizer / 统计开销；只做准确率判分即可。

如果你修改了 judge prompt 或想强制重算：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
ENV_FILE=.env.prune python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm_prune \
  --max_workers 16 \
  --skip_statistics \
  --recalculate
```

## 3. analysis_pipeline 已搬到 prune 版本

已复制到：

```text
SearchSwarm/harness_prune/analysis_pipeline/
```

没有复制：

- `outputs/`
- `__pycache__/`
- `models/`

语义相似度模型如果需要使用，会引用原位置：

```text
SearchSwarm/harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2
```

对应配置中写成：

```json
"model": "../harness/analysis_pipeline/models/paraphrase-multilingual-MiniLM-L12-v2"
```

注意：这个相对路径假设你从 `SearchSwarm/harness_prune` 目录运行分析命令。

## 4. 已新增的 prune 分析配置

### single vs prune

用于比较单 agent baseline 和 pruning swarm：

```text
analysis_pipeline/configs/single_vs_prune.example.json
```

运行：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/single_vs_prune.example.json
```

### swarm vs prune

用于比较原始 swarm 和 pruning swarm：

```text
analysis_pipeline/configs/swarm_vs_prune.example.json
```

运行：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_prune.example.json
```

### swarm vs prune，开启本地语义相似度模型

如果你想启用原来本地的 multilingual MiniLM 模型：

```text
analysis_pipeline/configs/swarm_vs_prune.semantic.example.json
```

运行：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_prune.semantic.example.json
```

## 5. 输出位置

analysis pipeline 的输出会写到：

```text
SearchSwarm/harness_prune/analysis_pipeline/outputs/
```

例如：

```text
analysis_pipeline/outputs/deepseek_v4_flash_50_swarm_vs_prune/
```

重点查看：

```text
report.md
tables/aligned_items.csv
tables/delegation_diagnostics.csv
tables/subagent_redundancy_details.csv
tables/aggregation_candidates.csv
cases/
```

## 6. prune 版本新增分析字段

prune 版本的 `analysis_pipeline/run_analysis.py` 已额外识别：

- `subagent_pruned`
- `subagent_total_budget_credit`
- `subagent_total_prune_judge_calls`
- `subagent_budget_credit`
- `subagent_prune_reason`
- `subagent_prune_confidence`
- `subagent_prune_judge_calls`

这些字段会进入相关 CSV 和 case study，方便分析：

- 哪些 sub-agent 被剪枝；
- 剪枝释放了多少预算；
- pruning judge 调用了多少次；
- prune 相比原 swarm 是否减少了 max-call / error / forced convergence。

## 7. 推荐执行顺序

建议顺序：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune

# 1. 先给 prune 结果判分
ENV_FILE=.env.prune python llm_judge.py \
  --input_folder results/deepseek-v4-flash_deepsearch_2505_50_swarm_prune \
  --max_workers 16 \
  --skip_statistics

# 2. 比较原始 swarm 和 prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/swarm_vs_prune.example.json

# 3. 可选：比较 single 和 prune
python analysis_pipeline/run_analysis.py \
  --config analysis_pipeline/configs/single_vs_prune.example.json
```

