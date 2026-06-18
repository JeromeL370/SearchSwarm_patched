# 动态 Sub-Agent 剪枝设计

本文档记录 `harness_prune` 中第一版基于剪枝的动态预算分配方案。该方案刻意保持保守：尽量保留原始 SearchSwarm 的任务划分方式，只在 sub-agent 执行阶段增加提前停止机制，并将未使用的预算回收给 main agent。

## 目标

当前观察到的主要问题是：不少 sub-agent 会消耗完整的 `SUB_AGENT_MAX_LLM_CALLS` 预算，却没有产出足够有价值的证据或结论；与此同时，main agent 后续可能缺少足够的剩余 call 次数来完成验证、聚合和最终回答。

本 patch 的目标是：

1. 识别中间轨迹已经不太可能继续产生价值的 sub-agent。
2. 在这些 sub-agent 消耗完整预算前提前剪枝。
3. 在日志和返回给 main agent 的报告中明确标记“被剪枝”。
4. 将被剪枝 sub-agent 未使用的 call 预算回收给 main agent。
5. 当出现不良 sub-agent 结果时，保守地降低后续尚未启动 sub-agent 的预算。

## 高层行为

main agent 调用 `call_sub_agent` 的方式保持不变：

```json
{
  "prompts": [
    {"goal": "...", "prompt": "..."},
    {"goal": "...", "prompt": "..."}
  ]
}
```

也就是说，子任务仍然由 main agent 一次性划分完成。harness 不会在执行前重写、合并或删除 main agent 已经规划好的子任务。

改动只发生在 `call_sub_agent` 内部的实际调度逻辑中：

- main agent 一次性提交的多个子任务会被顺序执行。
- 每个 sub-agent 启动时使用当前的 sub-agent call 预算。
- 在单个 sub-agent 运行过程中，一个额外的 judge sub-agent 会周期性判断当前 sub-agent 是否应该被剪枝。
- 如果某个 sub-agent 被剪枝，则将其未使用的 call 次数回收给 main agent。
- 每当出现不良 sub-agent 结果时，后续尚未启动的 sub-agent 的预算减 1。

第一版中，不良 sub-agent 结果包括：

- `pruned`
- `max_calls`
- `error`

`completed`、`timeout` 和 `token_limit` 第一版暂不触发后续预算递减，除非后续实验说明需要调整。

## 调度策略

第一版使用顺序调度：

```text
for subtask in prompts:
    run sub-agent with current_subagent_budget
    if status in {pruned, max_calls, error}:
        current_subagent_budget -= 1
    collect report
return all reports to main agent
```

预算递减策略保持保守：

- 每次不良结果只减少 `1` 次 call。
- 设置下限 `SUB_AGENT_MIN_LLM_CALLS`。
- 预算递减只影响尚未启动的 sub-agent。
- 不打断或修改当前正在运行的 sub-agent。
- 不重写后续 sub-agent 的 prompt。

这样可以让实验因果更清晰：主要变量是“剪枝和预算回收是否改善了 main agent 的最终聚合能力”。

## 基于 Judge 的剪枝

剪枝判断建议由一个额外的 judge sub-agent 完成，而不是只依赖硬编码 heuristic。

judge 的任务不是判断当前 sub-agent 是否已经解决问题，而是回答：

> 继续给当前 sub-agent 更多 LLM calls，是否仍然可能为 main agent 带来有用证据或推理？

judge 应该保守。如果不确定，就不剪枝。

### Judge 输入

pruning judge 应该接收以下信息：

- 原始主问题。
- 当前 sub-agent 的 `goal`。
- 当前 sub-agent 的 `prompt`。
- 当前 sub-agent 的最大 call 预算。
- 已经使用的 call 数。
- 剩余 call 数。
- 当前 sub-agent 最近若干轮 messages，或压缩后的轨迹片段。
- 已经发出的 search query。
- 已经访问的 URL，如果容易提取。
- 当前已有的 observation 和 partial finding。

实现时可以先只传最近若干轮 messages；如果后续发现现有 trajectory 中 query 和 URL 容易抽取，再扩展输入。

### Judge 输出

judge 应返回严格 JSON：

```json
{
  "decision": "KEEP",
  "confidence": 0.0,
  "reason": "...",
  "useful_findings_so_far": "...",
  "suggested_final_note_to_main": "..."
}
```

允许的 `decision`：

- `KEEP`
- `PRUNE`
- `UNCERTAIN`

只有当 `decision=PRUNE` 且 `confidence` 高于配置阈值时，才真正停止当前 sub-agent。

第一版建议阈值：

```env
SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD=0.8
```

### 剪枝判定标准

judge 只有在“继续运行大概率不会产生有用证据”时才应该选择 `PRUNE`。合理的剪枝信号包括：

- 当前 sub-agent 明显偏离了分配给它的子任务。
- 当前 sub-agent 反复发出相同或高度相似的 query，但没有带来新增证据。
- 当前 sub-agent 反复访问相同来源或相同类型来源，却没有抽取出有用事实。
- 工具调用连续失败，并且 sub-agent 没有调整策略。
- 轨迹中只有泛泛总结，没有具体实体、日期、引用、来源名或可验证发现。
- 已经消耗了若干 call，但仍没有任何可供 main agent 使用的 partial finding。
- 当前 sub-agent 明显围绕错误线索继续搜索，并且没有纠偏迹象。

judge 应在以下情况选择 `KEEP`：

- sub-agent 已经找到部分证据，但还需要整理或交叉验证。
- 当前方向虽然推进缓慢，但仍然与子任务相关。
- sub-agent 正在主动 cross-check 多个来源。
- 下一步动作清楚，并且看起来有价值。
- 子任务本身较难，“暂时没有答案”不足以说明继续运行是在浪费预算。

当证据混合、不确定是否该剪枝时，judge 应选择 `UNCERTAIN`。实现中 `UNCERTAIN` 与 `KEEP` 等价，即继续运行。

## 检查时机

不要在每一次 LLM call 后都调用 pruning judge，否则 judge 本身会带来过高额外成本。

第一版建议配置：

```env
SUB_AGENT_PRUNE_ENABLE=1
SUB_AGENT_PRUNE_JUDGE_ENABLE=1
SUB_AGENT_PRUNE_CHECK_AFTER_CALLS=3
SUB_AGENT_PRUNE_CHECK_INTERVAL=2
SUB_AGENT_PRUNE_CONFIDENCE_THRESHOLD=0.8
```

含义：

- 当前 sub-agent 使用 3 次 LLM call 后，第一次触发剪枝检查。
- 之后每 2 次 call 检查一次。
- 只有高置信度 `PRUNE` 才真正剪枝。

## 预算回收

如果某个 sub-agent 被剪枝，则计算：

```text
unused_budget = current_subagent_max_calls - subagent_llm_calls_used
```

然后将这部分 credit 回收到 main agent：

```text
main_remaining_calls += unused_budget
```

返回给 main agent 的 tool response 中也应该包含人类可读说明，让 main agent 知道某个 sub-agent 被提前剪枝：

```text
A sub-agent dispatched for goal "..." was pruned after N/M LLM calls.
Reason: ...
Partial findings, if any:
...
```

trajectory 日志中应包含结构化字段：

```json
{
  "status": "pruned",
  "prune_reason": "...",
  "prune_confidence": 0.85,
  "llm_calls": 4,
  "max_llm_calls": 10,
  "budget_credit": 6
}
```

## 后续 Sub-Agent 预算递减

每当某个 sub-agent 出现不良结果时，后续尚未启动的 sub-agent 的 call 预算减 1：

```text
if status in {"pruned", "max_calls", "error"}:
    current_subagent_budget = max(
        SUB_AGENT_MIN_LLM_CALLS,
        current_subagent_budget - 1
    )
```

这是动态预算分配的一个保守版本：

- 它假设连续出现不良 sub-agent 结果时，继续给后续 sub-agent 大额预算的边际收益可能较低。
- 它不会取消后续 sub-agent，只是轻微降低预算。
- 它能把更多总 call 预算留给 main agent 做最终聚合和验证。

第一版建议配置：

```env
SUB_AGENT_BUDGET_DECAY_ON_BAD_STATUS=1
SUB_AGENT_BUDGET_DECAY_AMOUNT=1
SUB_AGENT_MIN_LLM_CALLS=4
```

## 计划修改点

预计涉及文件：

- `tool_sub_agent.py`
- `react_agent.py`
- `.env.example`
- `README.md`

可能的代码改动：

1. 增加剪枝、judge 检查、预算回收、预算递减相关环境变量。
2. 让每个 `SubAgent` 实例接收本次运行自己的 `max_llm_calls`，而不是始终读取全局 `SUB_AGENT_MAX_LLM_CALLS`。
3. 在 `tool_sub_agent.py` 中增加 pruning judge 调用函数。
4. 在 sub-agent loop 中按配置间隔触发 judge 检查。
5. 从 `SubAgent.run` 返回结构化 pruning metadata。
6. 修改 `CallSubAgent.call`，按顺序执行 prompts，并在不良结果后更新后续 sub-agent 预算。
7. 在 `CallSubAgent` 实例上保存 `last_budget_credit`。
8. 在 `react_agent.py` 中，执行 `call_sub_agent` 后将 `last_budget_credit` 加回 `num_llm_calls_available`。
9. 将 pruning metadata 写入 `subagent_trajectories.jsonl`。
10. 在配置示例和 README 中记录所有新增环境变量。

## 实验解释

至少建议跑以下三组：

1. 原版 swarm harness。
2. `harness_prune` 但关闭 pruning。
3. `harness_prune` 开启 pruning 和预算回收。

重点统计指标：

- Pass@1 或 judge accuracy。
- main-agent 使用的 LLM call 数。
- sub-agent 使用的 LLM call 数。
- 被剪枝 sub-agent 数量。
- 达到 max-call 的 sub-agent 数量。
- 总回收 call 预算。
- final answer forced convergence 频率。

可能结果解释：

- 准确率提升：说明剪枝可能释放了预算，使 main agent 有更多 call 完成验证和聚合。
- 准确率不变但成本下降：说明剪枝减少了无效 sub-agent 消耗。
- 准确率下降：可能是 judge 太激进，顺序调度降低了并行探索多样性，或预算递减过强。

