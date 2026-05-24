#!/usr/bin/env python3
"""
run_longebench_eval.py
======================
Evaluates L-LLM on the official LongevityBench benchmark.
Uses the HuggingFace `datasets` library (downloads parquet once, no rate limits).

Prerequisites:
    pip install datasets openai

Usage:
    1. Set your tokens below (or as environment variables):
         HF_TOKEN   — from https://huggingface.co/settings/tokens  (read token)
         LLMAPI_KEY — your L-LLM API key

    2. Run:
         python run_longebench_eval.py

Output (written to results/ folder):
    longebench_results.jsonl   — one line per prediction
    longebench_summary.json    — per-task scores
    longebench_report.txt      — human-readable table
"""

import os, json, re, time, random, math
from collections import defaultdict

# ── FILL IN YOUR TOKENS HERE ─────────────────────────────────────────────────
HF_TOKEN   = os.environ.get("HF_TOKEN",   "YOUR_HF_DATASET_TOKEN")
LLMAPI_KEY = os.environ.get("LLMAPI_KEY", "YOUR_HF_TOKEN")
# ─────────────────────────────────────────────────────────────────────────────

ENDPOINT        = "https://swchnq0ekc3scmqw.us-east-2.aws.endpoints.huggingface.cloud/v1"
MODEL_ID        = "longevity-llm"
SAMPLE_PER_TASK = 80       # rows per task; None = run everything (~32k rows, many hours)
TEMPERATURE     = 0.0
RESULTS_DIR     = "results"
RANDOM_SEED     = 42
DATASET         = "insilicomedicine/longebench"
CONFIG          = "benchmark"
SPLIT           = "eval"

os.makedirs(RESULTS_DIR, exist_ok=True)
random.seed(RANDOM_SEED)

# Only run tasks relevant to our submission domain (NHANES clinical + mortality).
# Set to None to run all 22 tasks.
TASK_FILTER = [
    "LB-0030",   # NHANES Age / Multiclass
    "LB-0034",   # NHANES Age / Pairwise
    "LB-0038",   # NHANES Age / Regression
    "LB-0042",   # NHANES Mortality / Binary
    "LB-0046",   # NHANES Mortality / Multiclass
    "LB-0050",   # NHANES Mortality / Pairwise  ← most comparable to our LB-NEW-03
    "LB-0054",   # NHANES Mortality / Regression
]

# ── Step 1: load dataset via HuggingFace datasets library ────────────────────
print("Loading LongevityBench via datasets library (downloads parquet once) …")
try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: datasets library not installed. Run: pip install datasets")
    raise SystemExit(1)

ds = load_dataset(DATASET, CONFIG, split=SPLIT, token=HF_TOKEN)
print(f"  Loaded {len(ds)} rows total")

# ── Step 2: filter to tasks of interest ──────────────────────────────────────
if TASK_FILTER is not None:
    ds_filtered = ds.filter(lambda r: r["lb_id"] in TASK_FILTER)
    print(f"  After filter ({len(TASK_FILTER)} tasks): {len(ds_filtered)} rows")
else:
    ds_filtered = ds

# Group by task
task_rows = defaultdict(list)
for row in ds_filtered:
    task_rows[row["lb_id"]].append(dict(row))

print(f"  Tasks loaded: {sorted(task_rows.keys())}")

# ── Step 3: sample per task ───────────────────────────────────────────────────
if SAMPLE_PER_TASK is not None:
    for lb_id in task_rows:
        rows = task_rows[lb_id]
        if len(rows) > SAMPLE_PER_TASK:
            task_rows[lb_id] = random.sample(rows, SAMPLE_PER_TASK)

total_eval = sum(len(v) for v in task_rows.values())
print(f"Evaluating {total_eval} rows ({SAMPLE_PER_TASK or 'all'} per task)\n")

# ── L-LLM client ─────────────────────────────────────────────────────────────
from openai import OpenAI
llm = OpenAI(base_url=ENDPOINT, api_key=LLMAPI_KEY)

def call_llm(messages: list, task_format: str) -> tuple:
    max_tokens = 512 if task_format == "generation" else 128
    for attempt in range(3):
        try:
            resp = llm.chat.completions.create(
                model=MODEL_ID,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=max_tokens,
                timeout=120,   # NHANES profiles are long — need generous timeout
            )
            return resp.choices[0].message.content or "", resp.choices[0].finish_reason
        except Exception as e:
            err = str(e)
            if attempt < 2:
                wait = 10 * (attempt + 1)
                print(f"    [retry {attempt+1}] {err[:80]} — waiting {wait}s")
                time.sleep(wait)
            else:
                return f"ERROR: {err}", "error"
    return "ERROR: max retries", "error"

# ── Answer extraction ─────────────────────────────────────────────────────────
def extract_answer(raw: str, fmt: str) -> str:
    raw = raw.strip()
    if fmt == "generation":
        return raw

    # Explicit "answer is X"
    m = re.search(r'(?i)(?:answer is|answer:)\s*\(?([A-Fa-f0-9])\)?', raw)
    if m: return m.group(1).upper()

    # Bold letter **X**
    m = re.search(r'\*\*([A-Fa-f0-9])\*\*', raw)
    if m: return m.group(1).upper()

    # Standalone letter on its own line
    m = re.search(r'(?m)^\s*\(?([A-Fa-f0-9])\)?\s*$', raw)
    if m: return m.group(1).upper()

    # First standalone capital letter in text
    m = re.search(r'\b([A-F])\b', raw)
    if m: return m.group(1).upper()

    # Yes/No for binary tasks
    low = raw.lower()
    if re.search(r'\byes\b', low[:80]): return "yes"
    if re.search(r'\bno\b',  low[:80]): return "no"

    # Number for regression
    m = re.search(r'[-+]?\d+(?:\.\d+)?', raw)
    if m: return m.group(0)

    return raw[:60]


def gold_answer(row: dict) -> str:
    """The gold answer is the last assistant message in the conversation.

    NOTE: We do NOT call extract_answer() on the gold — we take it raw and
    normalise only case/whitespace.  The official dataset gold answers are
    already the canonical letter ("A", "B", …) or value.
    """
    msgs = row.get("messages", [])
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    for msg in reversed(msgs):
        if msg.get("role") == "assistant":
            raw = msg.get("content", "").strip()
            # Normalise: trim whitespace, uppercase single letter answers
            if len(raw) == 1 and raw.upper() in "ABCDEF":
                return raw.upper()
            # Multi-char gold: lowercase for case-insensitive comparison downstream
            return raw.lower().strip()
    return ""


# ── Scoring ───────────────────────────────────────────────────────────────────
def jaccard(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta and not tb: return 1.0
    if not ta or not tb:  return 0.0
    return len(ta & tb) / len(ta | tb)

def score_row(pred: str, gold: str, metric: str) -> float:
    if metric == "accuracy":
        return float(pred.strip().upper() == gold.strip().upper())
    if metric == "mae":
        try:    return abs(float(pred) - float(gold))
        except: return float("nan")
    if metric == "jaccard":
        return jaccard(pred, gold)
    return 0.0

# ── Step 4: evaluate ──────────────────────────────────────────────────────────
results_path = os.path.join(RESULTS_DIR, "longebench_results.jsonl")
task_scores  = defaultdict(list)
done = 0

with open(results_path, "w") as fout:
    for lb_id, rows in sorted(task_rows.items()):
        fmt    = rows[0]["format"]
        metric = rows[0]["metric"]
        name   = rows[0]["display_name"]
        print(f"  {lb_id:<12} {name:<42} {metric:<10} n={len(rows)}")

        for row in rows:
            # Parse messages (may be a string in the dataset)
            msgs = row.get("messages", [])
            if isinstance(msgs, str):
                msgs = json.loads(msgs)

            # Build prompt: system + last user only (strips huge data payloads slightly)
            sys_msgs  = [m for m in msgs if m.get("role") == "system"]
            user_msgs = [m for m in msgs if m.get("role") == "user"]
            prompt    = sys_msgs + user_msgs[-1:]

            raw, finish = call_llm(prompt, fmt)
            pred        = extract_answer(raw, fmt)
            gold        = gold_answer(row)
            s           = score_row(pred, gold, metric)

            # Print first 3 rows of each task for quick sanity check
            if done < 3 or (done % 20 == 0 and done < 10):
                ok = "✓" if (s == 1.0 or (metric == "mae" and not math.isnan(s))) else "✗"
                print(f"    [{ok}] pred={pred!r:15s} gold={gold!r:10s} raw[:60]={raw[:60]!r}")

            record = {
                "lb_id":        lb_id,
                "display_name": name,
                "format":       fmt,
                "metric":       metric,
                "predicted":    pred,
                "gold":         gold,
                "score":        s if not math.isnan(s) else None,
                "finish_reason": finish,
            }
            fout.write(json.dumps(record) + "\n")
            if not math.isnan(s):
                task_scores[lb_id].append(s)
            done += 1
            if done % 20 == 0:
                pct = done / total_eval * 100
                print(f"    … {done}/{total_eval} ({pct:.0f}%)")
            time.sleep(0.05)   # gentle pacing; no rate-limit concerns with datasets lib

print(f"\nFinished. {done} rows evaluated.")

# ── Step 5: summarise ─────────────────────────────────────────────────────────
summary = {}
for lb_id, scores in sorted(task_scores.items()):
    row0   = task_rows[lb_id][0]
    avg    = sum(scores) / len(scores) if scores else float("nan")
    summary[lb_id] = {
        "display_name": row0["display_name"],
        "domain":       row0["domain"],
        "format":       row0["format"],
        "metric":       row0["metric"],
        "n":            len(scores),
        "score":        round(avg, 4),
    }

with open(os.path.join(RESULTS_DIR, "longebench_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# ── Step 6: text report ───────────────────────────────────────────────────────
report_path = os.path.join(RESULTS_DIR, "longebench_report.txt")
acc_scores, mae_scores, jac_scores = [], [], []

with open(report_path, "w") as f:
    f.write("=" * 68 + "\n")
    f.write("L-LLM on Official LongevityBench Benchmark (NHANES tasks)\n")
    f.write(f"Model: {MODEL_ID}  |  Sample: {SAMPLE_PER_TASK} per task\n")
    f.write("=" * 68 + "\n\n")
    f.write(f"  {'Task':<12} {'Name':<42} {'Metric':<10} {'Score':>7}  n\n")
    f.write("  " + "-" * 65 + "\n")
    for lb_id, info in summary.items():
        s = info["score"]
        f.write(f"  {lb_id:<12} {info['display_name']:<42} {info['metric']:<10} {s:>7.4f}  {info['n']}\n")
        if info["metric"] == "accuracy": acc_scores.append(s)
        if info["metric"] == "mae":      mae_scores.append(s)
        if info["metric"] == "jaccard":  jac_scores.append(s)
    f.write("\n" + "  " + "-" * 65 + "\n")
    if acc_scores:
        f.write(f"  Avg accuracy  ({len(acc_scores)} tasks): {sum(acc_scores)/len(acc_scores):.4f}\n")
    if mae_scores:
        f.write(f"  Avg MAE       ({len(mae_scores)} tasks): {sum(mae_scores)/len(mae_scores):.4f}\n")
    if jac_scores:
        f.write(f"  Avg Jaccard   ({len(jac_scores)} tasks): {sum(jac_scores)/len(jac_scores):.4f}\n")

# ── Print report to console ───────────────────────────────────────────────────
with open(report_path) as f:
    print(f.read())

print(f"Report:  {report_path}")
print(f"Summary: {os.path.join(RESULTS_DIR, 'longebench_summary.json')}")
print(f"Rows:    {results_path}")
