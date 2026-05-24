# OrganAge Biomarker Benchmark
**LongevityLLM Benchmarking Hackathon — Track 01 — May 2026**

Three novel benchmark tasks probing L-LLM capabilities absent from all 22 existing LongevityBench tasks: aging mechanism attribution, biomarker trajectory direction, and pairwise mortality risk ranking.

GitHub: https://github.com/mimepsilon/organage-longevitybench

---

## Quick Start (one command)

```bash
pip install openai
bash run_hackathon.sh
```

That's it. The script installs dependencies, builds the benchmark tasks, runs a 5-row sanity check, then runs the full evaluation and prints the gap analysis report.

**Pre-computed results are already in `results/`** — if the endpoint is unavailable, skip to Step 4 below.

---

## Prerequisites

- Python 3.8+
- `pip install openai` (auto-run by the script)
- Internet access to the L-LLM endpoint (see below)

No GPU, no local model download required.

---

## L-LLM Endpoint & Token

The scripts connect to the hackathon-provided L-LLM endpoint automatically:

| Setting | Value |
|---------|-------|
| Endpoint | `https://swchnq0ekc3scmqw.us-east-2.aws.endpoints.huggingface.cloud/v1` |
| Token | `YOUR_HF_TOKEN` |
| Model | `longevity-llm` |

To override: `LLM_ENDPOINT=https://... HF_TOKEN=hf_... bash run_hackathon.sh`

---

## What Each Script Does

| Script | Purpose |
|--------|---------|
| `build_benchmark.py` | Builds `benchmark_tasks/*.jsonl` from the OrganAge database |
| `run_eval.py` | Evaluates L-LLM on all 3 tasks, writes `results/lb_new_0*_results.jsonl` |
| `score_results.py` | Computes balanced accuracy + macro-F1, writes `results/summary.json` |
| `analyze_thinking.py` | Scores thinking-mode traces, writes `results/thinking_analysis.json` |
| `run_longebench_eval.py` | Runs L-LLM on 7 official NHANES tasks from `insilicomedicine/longebench` |
| `run_hackathon.sh` | Runs everything end-to-end |

To run a single task with 5 rows (quick test):
```bash
python3 run_eval.py --task 01 --limit 5
```

---

## The Three Tasks

| Task ID | Name | Format | Items | Random Baseline |
|---------|------|--------|-------|-----------------|
| LB-NEW-01 | Mechanism Attribution MCQ | 6-class | 147 | 16.7% |
| LB-NEW-02 | Biomarker Trajectory Direction | Ternary | 153 | 33.3% |
| LB-NEW-03 | Pairwise Mortality Ranking | Binary | 300 | 50.0% |

---

## Pre-Computed Results

Results from our evaluation run are already in `results/`:

```
results/lb_new_01_results.jsonl   ← per-row predictions, LB-NEW-01
results/lb_new_02_results.jsonl   ← per-row predictions, LB-NEW-02
results/lb_new_03_results.jsonl   ← per-row predictions, LB-NEW-03
results/summary.json              ← per-task scores
results/gap_report.txt            ← human-readable summary
results/longebench_results.jsonl  ← official NHANES task results (7 tasks)
results/longebench_report.txt     ← official benchmark summary
results/thinking_analysis.json    ← thinking-mode trace analysis
```

Key numbers:
- LB-NEW-01: **86.3%** balanced accuracy (vs 16.7% random), macro-F1 0.855
- LB-NEW-02: **62.6%** balanced accuracy (vs 33.3% random), macro-F1 0.560
- LB-NEW-03: **68.0%** balanced accuracy (vs 50.0% random), macro-F1 0.652

---

## Reproducing Results

```bash
# Full evaluation (~10–20 min)
python3 run_eval.py --task all --workers 6

# Score
python3 score_results.py

# View report
cat results/gap_report.txt
```

All runs use `random.seed(42)` and `temperature=0.0` for reproducibility.
Each result row includes: `lb_id`, `input_hash`, `raw_response`, `predicted`, `gold`, `finish_reason`, `usage` (token counts), `latency_s`.
