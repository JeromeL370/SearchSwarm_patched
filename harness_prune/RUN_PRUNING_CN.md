# harness_prune 运行说明：开启 pruning 与预算回收

本文档说明如何在 WSL 中运行 `harness_prune` 的剪枝版 SearchSwarm。该版本会：

1. 保持 main agent 一次性划分多个 sub-task 的行为。
2. 在 `call_sub_agent` 内部按顺序实际执行这些 sub-agent。
3. 用额外的 pruning judge 周期性判断当前 sub-agent 是否应该提前停止。
4. 若 sub-agent 被剪枝，则将未使用的 sub-agent call 预算回收给 main agent。
5. 若 sub-agent 状态为 `pruned`、`max_calls` 或 `error`，则后续尚未启动的 sub-agent 预算减 1。

## 1. 进入 WSL 项目目录

Windows 路径：

```text
E:\校内记录\2026上半年\SAItask\SearchSwarm\harness_prune
```

在 WSL 中通常对应：

```bash
/mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
```

进入目录：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
```

如果你的 WSL 挂载路径不同，可以先查看：

```bash
ls /mnt
```

## 2. 推荐配置方式

建议不要直接覆盖已有 `.env.swarm`，而是复制一份新配置：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
cp .env.swarm .env.prune
```

然后编辑 `.env.prune`：

```bash
nano .env.prune
```

在 `.env.prune` 末尾加入以下配置：

```env
# 为剪枝实验单独命名，避免覆盖 baseline 结果。
EXPERIMENT_NAME=deepsearch_2505_50_swarm_prune

# 开启 pruning judge 与预算回收。
SUB_AGENT_PRUNE_ENABLE=1
SUB_AGENT_PRUNE_JUDGE_ENABLE=1
SUB_AGENT_RETURN_UNUSED_BUDGET=1

# pruning judge 检查频率。
SUB_AGENT_PRUNE_CHECK_AFTER_CALLS=3
SUB_AGENT_PRUNE_CHECK_INTERVAL=2
SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD=0.8
SUB_AGENT_PRUNE_JUDGE_MAX_TOKENS=1024
SUB_AGENT_PRUNE_RECENT_MESSAGES=8

# 出现 pruned / max_calls / error 后，后续 sub-agent 预算递减。
SUB_AGENT_BUDGET_DECAY_ON_BAD_STATUS=1
SUB_AGENT_BUDGET_DECAY_AMOUNT=1
SUB_AGENT_MIN_LLM_CALLS=4
```

如果想更保守，可以把剪枝阈值调高：

```env
SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD=0.9
```

如果想减少 judge 成本，可以降低检查频率：

```env
SUB_AGENT_PRUNE_CHECK_AFTER_CALLS=4
SUB_AGENT_PRUNE_CHECK_INTERVAL=3
```

## 3. WSL 运行命令

运行开启 pruning 与预算回收的版本：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
ENV_FILE=.env.prune bash run_react_infer.sh
```

如果之后要切回普通 swarm 配置：

```bash
cd /mnt/e/校内记录/2026上半年/SAItask/SearchSwarm/harness_prune
ENV_FILE=.env.swarm bash run_react_infer.sh
```

## 4. PowerShell 备用命令

如果你临时不用 WSL，而是在 PowerShell 中运行，则命令是：

```powershell
cd E:\校内记录\2026上半年\SAItask\SearchSwarm\harness_prune
$env:ENV_FILE=".env.prune"
bash run_react_infer.sh
```

普通 swarm 配置：

```powershell
cd E:\校内记录\2026上半年\SAItask\SearchSwarm\harness_prune
$env:ENV_FILE=".env.swarm"
bash run_react_infer.sh
```

## 5. 输出位置

输出仍然由 `.env.prune` 中的以下字段控制：

```env
OUTPUT_PATH=./results
EXPERIMENT_NAME=deepsearch_2505_50_swarm_prune
```

因此结果默认会写到：

```text
SearchSwarm/harness_prune/results/<MODEL_PATH>_deepsearch_2505_50_swarm_prune/
```

重点查看：

```text
iter1.jsonl
subagent_trajectories.jsonl
```

`subagent_trajectories.jsonl` 中新增或重点关注的字段包括：

```json
{
  "status": "pruned",
  "llm_calls": 4,
  "max_llm_calls": 16,
  "budget_credit": 12,
  "prune_reason": "...",
  "prune_confidence": 0.85,
  "prune_judge_calls": 1,
  "prune_decision": {
    "decision": "PRUNE",
    "confidence": 0.85,
    "reason": "..."
  }
}
```

## 6. 预期现象

开启 pruning 后，`call_sub_agent` 内部不再一次性并行启动所有 sub-agent，而是：

```text
第 1 个 sub-agent 运行
若 pruned / max_calls / error，则后续 sub-agent 预算减 1
第 2 个 sub-agent 运行
...
全部 sub-agent 报告返回 main agent
若有 pruning，则未使用预算加回 main agent
```

注意：任务划分和信息流仍然是逻辑并行的。main agent 一次性给出所有 subtask；前一个 sub-agent 的结果不会进入后一个 sub-agent 的 prompt。串行执行只影响执行形式和后续预算。

main agent 收到的 tool response 中会出现类似说明：

```text
[Budget recycling notice]
N unused sub-agent LLM call(s) were returned to the main agent because pruning stopped unproductive work.
```

被剪枝的 sub-agent 会显示：

```text
A sub-agent dispatched for goal "..." was pruned after N/M LLM calls.
Reason: ...
Budget credit returned to main agent: ...
Partial report:
...
```

## 7. 对照实验建议

你计划直接运行开启 pruning 的版本即可。如果后续要做对照，建议至少保留三组：

1. 原版 `SearchSwarm/harness` 的 swarm baseline。
2. `SearchSwarm/harness_prune` 但设置 `SUB_AGENT_PRUNE_ENABLE=0`。
3. `SearchSwarm/harness_prune` 且设置 `SUB_AGENT_PRUNE_ENABLE=1`。

这样可以区分：

- 复制后的 harness 是否与原版行为一致。
- 顺序执行本身的影响。
- pruning 与预算回收的实际影响。

## 8. 注意事项

- 本说明只用于 inference，不会自动运行 judge scoring。
- pruning judge 会带来额外模型调用成本，`prune_judge_calls` 会单独记录。
- 如果发现 accuracy 下降，优先尝试提高 `SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD`，例如从 `0.8` 调到 `0.9`。
- 如果发现几乎没有 sub-agent 被剪枝，可以降低阈值或提前检查，例如 `SUB_AGENT_PRUNE_CHECK_AFTER_CALLS=2`。

