# 输出文件阅读指南

这个 analysis pipeline **不会写入 `results/`**。它只把各个 run folder 当作只读输入，所有分析产物都会写到：

```text
analysis_pipeline/outputs/<analysis_name>/
```

建议按下面顺序阅读。

## 1. `report.md`

先看这个文件。它是最短的总览，包含：

- 对齐了多少题；
- baseline 和 candidate 的正确率；
- candidate 相比 baseline 多做对/少做对了哪些数量；
- main agent / subagent 的工具调用总量；
- 重复劳动信号；
- 聚合错误候选数量；
- 动态分配标签数量。

可以把它当作后续表格和 case 文件的目录。

## 2. `tables/method_pair_outcomes.csv`

这是 single vs swarm 的结果四象限。

关键行：

- `both_correct`：两种方法都答对；
- `baseline_correct_candidate_wrong`：single 对，swarm 错；
- `baseline_wrong_candidate_correct`：single 错，swarm 对；
- `both_wrong`：两种方法都错。

这个文件回答最高层问题：swarm 到底提升了、伤害了，还是只是多花了 budget。

## 3. `tables/aligned_items.csv`

这是最核心的逐题大表，一题一行。

常用列：

- `item_index`, `item_id`：人工阅读用的题目编号；
- `question`, `answer`：题目和标准答案；
- `question_id`：内部稳定哈希 ID，用于跨文件 join，不建议人工直接阅读；
- `outcome`：single-vs-swarm 正确性类别；
- `difficulty_proxy`：基于 baseline 表现估计的题目难度；
- `swarm_delegation_label`：是否触发 over/under/budget-failure 标签；
- `delta_total_llm_calls`：swarm 比 single 多消耗的 LLM calls；
- `single_*`, `swarm_*`：两种方法各自的指标。

适合用来筛选值得深入看的 case。

## 4. `tables/tool_use_summary.csv`

用于论文式 tool-use study。

它按两个维度拆分：

- run：`single`、`swarm`，或之后的新方法；
- scope：`main` vs `subagent`。

重点列：

- `search_query_count`
- `visit_url_count`
- `call_sub_agent_calls`
- `subagent_requested_count`

如果 swarm 机制符合预期，通常应该看到 main agent 更多使用 `visit` 和 `call_sub_agent`，而不是完全自己搜索。

## 5. `tables/redundancy_by_item.csv`

用于分析“重复劳动”。

重点列：

- `main_subagent_url_jaccard`：main agent 和 subagent 访问 URL 的重叠率；
- `main_subagent_domain_jaccard`：main agent 和 subagent 访问域名的重叠率；
- `main_subagent_query_jaccard`：main agent 和 subagent 搜索 query 的文本相似度；
- `main_subagent_query_semantic_similarity`：main agent 和 subagent 搜索 query 的语义相似度；未启用语义模型时退化为词面 Jaccard；
- `main_final_subagent_report_url_jaccard`：main final answer 中引用/出现的 URL 与 subagent report 中 URL 的重叠率；
- `subagent_avg_pairwise_url_jaccard`：subagent 两两之间的平均 URL 重叠率；
- `subagent_avg_pairwise_domain_jaccard`：subagent 两两之间的平均域名重叠率；
- `subagent_avg_pairwise_query_jaccard`：subagent 两两之间的平均 query 相似度；
- `subagent_avg_pairwise_query_semantic_similarity`：subagent 两两之间的平均 query 语义相似度；未启用语义模型时退化为词面 Jaccard；
- `subagent_avg_pairwise_report_url_jaccard`：subagent report 之间引用 URL 的平均重叠率；
- `subagent_max_pairwise_url_jaccard`：subagent 两两之间最高 URL 重叠率；
- `subagent_later_only_repeat_count`：后来的 subagent 中，有几个没有新增任何 URL；
- `subagent_marginal_new_urls`：每个 subagent 按顺序新增了多少 unique URL。

高 overlap 加低 marginal new URLs，通常就是重复劳动证据。

## 6. `tables/subagent_redundancy_details.csv`

这是重复劳动分析的逐 subagent 明细表。

重点列：

- `subagent_goal`：main agent 分配给这个 subagent 的任务；
- `subagent_prompt`：完整派发 prompt；
- `subagent_queries`：这个 subagent 实际发出的搜索 query；
- `subagent_visit_urls`：这个 subagent 实际访问的 URL；
- `subagent_new_unique_urls`：相对前面 subagent 新增的 unique URL；
- `subagent_report_urls`：这个 subagent 最终 report 中出现/引用的 URL；
- `subagent_candidate_answer`：从 subagent report 中启发式抽取出的候选答案；
- `subagent_new_unique_url_count`：该 subagent 新增 URL 数量。
- `brief_question_jaccard`：subagent goal/prompt 与原题的文本相似度；
- `query_question_jaccard`：subagent queries 与原题的文本相似度。
- `brief_question_semantic_similarity`：subagent goal/prompt 与原题的语义相似度；
- `query_question_semantic_similarity`：subagent queries 与原题的语义相似度。

如果你要判断“它们是不是在做重复工作”，优先看这个表和 `cases/redundancy_candidates.md`。

## 7. `tables/question_type_redundancy_summary.csv`

按题目类型聚合冗余/重复指标，用于观察“什么问题更容易触发这类问题”。

题型是基于题面关键词的轻量启发式分类，一题可以有多个标签。

重点列：

- `question_type`：题型标签；
- `subagent_use_rate`：该类题启用 subagent 的比例；
- `multi_subagent_rate`：该类题派多个 subagent 的比例；
- `avg_main_subagent_url_jaccard`：该类题 main-subagent 来源重叠均值；
- `avg_main_subagent_query_jaccard`：该类题 main-subagent query 相似度均值；
- `avg_main_subagent_query_semantic_similarity`：该类题 main-subagent query 语义相似度均值；
- `avg_subagent_pairwise_query_jaccard`：该类题 subagent 之间 query 相似度均值；
- `avg_subagent_pairwise_query_semantic_similarity`：该类题 subagent 之间 query 语义相似度均值；
- `avg_delta_total_llm_calls`：candidate 比 baseline 多消耗的 LLM calls 均值。

这个表适合写全局类型分析。

## 8. `tables/delegation_diagnostics.csv`

用于分析“动态分配是否合理”。

重点列：

- `difficulty_proxy`：`easy`、`medium`、`hard`，由 baseline 正确性和成本估计；
- `candidate_subagent_runs`：candidate 派了多少 subagent；
- `candidate_subagent_failures`：subagent error、max_calls、token_limit、timeout 等失败信号；
- `delegation_label`：启发式诊断标签。

当前标签：

- `over_delegation`：baseline 看起来是简单题，但 swarm 派了较多 subagent；
- `under_delegation`：baseline 看起来是难题，但 swarm 没有派 subagent；
- `budget_failure`：派了较多 subagent，但仍然失败或触发 limit/error。

## 9. `tables/aggregation_candidates.csv`

用于聚合错误研究，但它**不是最终 judge 结论**。

这个表只是用确定性启发式筛出值得人工或 LLM judge 进一步看的候选 case。

重点列：

- `aggregation_candidate_tag`
- `main_prediction`
- `main_is_correct`
- `subagent_goal`
- `subagent_candidate_answer`
- `subagent_gold_answer_mentioned`
- `subagent_main_prediction_mentioned`

它主要帮助你找这类 case：

- 多数 subagent 似乎提到了正确答案，但 main 最终错了；
- subagent 之间有分歧，并且 main 错了；
- main 答对了，但存在不清楚或可能误导的 subagent report。

## 10. `tables/aggregation_trace_by_item.csv`

用于看 main agent 是如何聚合 subagent 结果的。

重点列：

- `phase`：聚合阶段；
  - `dispatch`：main 调用 subagent；
  - `subagent_result_observed`：main 收到 subagent report；
  - `main_after_subagent`：收到 report 后，main 的后续推理/搜索/工具调用；
  - `main_final_after_subagent`：最终回答阶段；
- `tool_summary`：该 turn 使用了什么工具；
- `content_excerpt`：该 turn 的内容摘要；
- `final_prediction`：最终答案。

做 failure case study 时，建议把这个表和 `subagent_redundancy_details.csv` 一起看：

- subagent 各自查了什么；
- main 收到什么；
- main 后续有没有验证；
- main 最终采纳了哪个说法。

## 11. `tables/subagent_judge_input.jsonl`

这是给后续自定义 LLM judge 用的输入文件。

每一行是一个 subagent report，包含：

- question；
- gold answer；
- main prediction；
- main correctness；
- subagent goal；
- subagent candidate answer；
- full subagent report。

之后你自己的 judge 可以读取这个文件，输出结构化标签，例如：

- `correct`
- `incorrect`
- `unclear`
- `contradicts_main`
- `supports_main`

## 12. `cases/*.md`

这些是更适合人工阅读的 case 入口。

- `aggregation_candidates.md`：聚合错误候选；
- `redundancy_candidates.md`：重复劳动候选，包含每个 subagent 的 goal、queries、visited URLs 和新增 URLs；
- `delegation_candidates.md`：动态分配问题候选。

如果只是做 qualitative case study，通常先看这些文件会比直接看 CSV 更舒服。

其中 `aggregation_candidates.md` 里也会嵌入对应 item 的 main aggregation trace，便于直接做 case study。

## 13. `figures/*.png`

图表只有在安装了 `matplotlib` 时才会生成。

当前图表：

- `tool_use_counts.png`：不同 run/scope 的工具调用堆叠图；
- `outcome_counts.png`：single-vs-swarm 四象限数量；
- `delegation_scatter.png`：baseline 成本 vs swarm subagent 数；
- `url_overlap_hist.png`：subagent URL 重叠率分布。

如果没有 `matplotlib`，表格和报告仍然会正常生成。

## 配置文件

- `configs/single_vs_swarm.example.json`：推荐使用，不依赖 PyYAML；
- `configs/single_vs_swarm.example.yaml`：同样配置的 YAML 版本。

运行方式：

```bash
cd SearchSwarm/harness
python analysis_pipeline/run_analysis.py --config analysis_pipeline/configs/single_vs_swarm.example.json
```
