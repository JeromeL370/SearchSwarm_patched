# SearchSwarm Analysis Pipeline

This folder is intentionally separate from `results/`.

The pipeline treats run folders as read-only inputs and writes every table, figure,
case-study file, and report under `analysis_pipeline/outputs/`.

## Run

```bash
cd SearchSwarm/harness
python analysis_pipeline/run_analysis.py --config analysis_pipeline/configs/single_vs_swarm.example.yaml
```

If `PyYAML` is not installed, use the JSON config:

```bash
python analysis_pipeline/run_analysis.py --config analysis_pipeline/configs/single_vs_swarm.example.json
```

## Optional Semantic Similarity

The config includes an optional lightweight embedding model for semantic
similarity. It is disabled by default so the pipeline can run without extra
downloads.

To enable it, set:

```json
"semantic_similarity": {
  "enabled": true,
  "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "device": "auto",
  "local_files_only": false
}
```

The model is loaded through `transformers` with mean pooling. On a machine with an
8GB GPU, the default multilingual MiniLM model should be light enough for this
analysis. If loading fails and `fail_on_unavailable` is `false`, the pipeline
falls back to lexical Jaccard metrics.

Or use the ready-made config:

```bash
python analysis_pipeline/run_analysis.py --config analysis_pipeline/configs/single_vs_swarm.semantic.example.json
```

## Outputs

- `tables/aligned_items.csv`: one row per aligned question.
- `tables/tool_use_summary.csv`: main/subagent tool-use counts by run.
- `tables/redundancy_by_item.csv`: URL/source overlap diagnostics.
- `tables/delegation_diagnostics.csv`: over/under-delegation and budget-failure labels.
- `tables/aggregation_candidates.csv`: non-LLM aggregation-error candidates for later judging.
- `tables/subagent_judge_input.jsonl`: compact input for a future custom subagent judge.
- `figures/*.png`: compact figures when `matplotlib` is available.
- `report.md`: short analysis report with headline findings.
- `manifest.json`: inputs, config, and generation metadata.

See `output_guide.md` for how to read each output file.

## Design

The script is adapter-oriented:

- run inputs can be added in config without writing into the original run folders;
- existing `iter*_scored.jsonl` files are used when available;
- custom judge outputs can be supported later by adding a small loader/adapter;
- aggregation-error analysis is split into deterministic candidate mining first and
  optional LLM judging later.
