"""
OrganAge LongevityBench — Evaluation Runner
============================================
Runs L-LLM against all 3 novel benchmark tasks and logs everything
required for reproducibility.

Usage:
  pip install openai
  python3 run_eval.py [--task all|01|02|03] [--think] [--limit N] [--workers N]

Output: results/  (per-task JSONL logs)
"""

import argparse, json, re, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Configuration ────────────────────────────────────────────
# Live endpoint confirmed by organizers (may take 2-3 min to wake from zero-scale)
ENDPOINT_OPTIONS = [
    "https://swchnq0ekc3scmqw.us-east-2.aws.endpoints.huggingface.cloud/v1",  # ← LIVE (confirmed May 2026)
    "https://sqrq2pj09htgequ0.us-east-2.aws.endpoints.huggingface.cloud/v1",  # fallback
    "https://saujlffcxf20v74m.us-east-2.aws.endpoints.huggingface.cloud/v1",  # guide placeholder
]
TOKEN_OPTIONS = [
    os.environ.get("HF_TOKEN", "YOUR_HF_TOKEN"),
]
ENDPOINT = os.environ.get("LLM_ENDPOINT", ENDPOINT_OPTIONS[0])
HF_TOKEN = TOKEN_OPTIONS[0]
MODEL      = "longevity-llm"          # will auto-correct from /v1/models if different
MAX_TOKENS_DEFAULT  = 200
MAX_TOKENS_THINKING = 2500
TEMPERATURE = 0.0
MAX_WORKERS = 6                        # ≤8 as per hackathon rules

TASKS = {
    "01": Path("benchmark_tasks/lb_new_01_mechanism_mcq_eval.jsonl"),
    "02": Path("benchmark_tasks/lb_new_02_trajectory_ternary_eval.jsonl"),
    "03": Path("benchmark_tasks/lb_new_03_mortality_pairwise_eval.jsonl"),
}

OUT = Path("results")
OUT.mkdir(exist_ok=True)

# ── Model name auto-detect + endpoint/token fallback ─────────
def get_working_client():
    """Try every combination of endpoint × token until one works."""
    from openai import OpenAI
    for ep in ENDPOINT_OPTIONS:
        for tok in TOKEN_OPTIONS:
            try:
                c = OpenAI(base_url=ep, api_key=tok)
                # Use /health first (no auth on most vLLM deployments)
                import urllib.request
                health_url = ep.replace("/v1", "") + "/health"
                try:
                    urllib.request.urlopen(health_url, timeout=5)
                    print(f"  ✓ Health check OK: {health_url}")
                except Exception:
                    pass  # health endpoint might not exist, continue anyway
                models = c.models.list()
                names = [m.id for m in models.data]
                print(f"  ✓ Connected  endpoint={ep.split('.')[0].split('/')[-1]}  token={tok[:12]}...")
                print(f"  Available models: {names}")
                return c, names[0] if names else MODEL
            except Exception as e:
                code = "401" if "401" in str(e) else "ERR"
                print(f"  [{code}] {ep.split('.')[0].split('/')[-1]} / token={tok[:10]}...")
    print("""
  ✗ All endpoint/token combinations failed.

  Most likely fixes:
  1. The hackathon endpoint URL changed — check the Discord/Slack for today's live URL.
     Then run:  LLM_ENDPOINT=https://NEW-URL.../v1 python3 run_eval.py --limit 5
  2. Ask organizers for a fresh access token, then:
             HF_TOKEN=hf_new_token python3 run_eval.py --limit 5
  3. The endpoint might not need any auth — try:
             LLM_ENDPOINT=https://saujlffcxf20v74m.us-east-2.aws.endpoints.huggingface.cloud/v1 \\
             HF_TOKEN=any python3 run_eval.py --limit 5
""")
    raise SystemExit(1)

def get_model_name(client):
    try:
        models = client.models.list()
        names = [m.id for m in models.data]
        if names:
            print(f"  Available models: {names}")
            return names[0]
    except Exception as e:
        print(f"  Could not list models ({e}), using '{MODEL}'")
    return MODEL

# ── Answer extraction ────────────────────────────────────────
LETTER_RE = re.compile(r"(?<![A-Za-z])([A-F])(?![A-Za-z])")
TRAJ_RE   = re.compile(r"\b(non[-\s]?monotonic|increases?|decreases?)\b", re.IGNORECASE)
TRAJ_NORM = {"increase": "increases", "decrease": "decreases",
             "nonmonotonic": "non-monotonic", "non monotonic": "non-monotonic",
             "non-monotonic": "non-monotonic"}

def strip_thinking(raw: str):
    """Remove <think>...</think> block and return (think_trace, answer)."""
    m = re.search(r"(?:<think>)?(.*?)</think>\s*", raw, flags=re.DOTALL)
    if m and "</think>" in raw:
        return m.group(1).strip(), raw[m.end():].strip()
    return None, raw.strip()


def extract_answer(raw: str, fmt: str) -> str:
    _, answer = strip_thinking(raw)
    answer = answer.strip()

    if fmt in ("multiclass", "pairwise", "binary"):
        # Try to find last standalone letter A-F
        hits = LETTER_RE.findall(answer)
        if hits:
            return hits[-1].upper()
        # Fallback: first capitalised letter
        for c in answer:
            if c.upper() in "ABCDEF":
                return c.upper()
        return answer[:1].upper() or "?"

    if fmt == "ternary":
        # Map to canonical form
        lower = answer.lower().strip()
        for key, val in TRAJ_NORM.items():
            if key in lower:
                return val
        hits = TRAJ_RE.findall(lower)
        if hits:
            h = hits[-1].lower().replace(" ", "-")
            return TRAJ_NORM.get(h, h)
        return lower[:20]

    if fmt == "regression":
        m2 = re.search(r"-?\d+\.?\d*", answer)
        return m2.group() if m2 else answer[:10]

    return answer[:50]


# ── Single request ────────────────────────────────────────────
def call_model(client, row, model_name, enable_thinking, max_tokens):
    msgs = row["messages"][:-1]          # drop gold answer
    gold = row["messages"][-1]["content"].strip()
    fmt  = row["format"]

    # chat_template_kwargs goes directly in the payload body (per organizer's ask.py)
    # enable_thinking=False by default — thinking mode causes miles of tokens + timeouts
    thinking = enable_thinking if enable_thinking is not None else False
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}}}

    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
            **extra,
        )
        raw      = resp.choices[0].message.content or ""
        finish   = resp.choices[0].finish_reason
        usage    = {
            "prompt_tokens":     resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens":      resp.usage.total_tokens,
        }
        think_trace, _ = strip_thinking(raw)
        pred = extract_answer(raw, fmt)
        latency_s = round(time.time() - t0, 2)

        return {
            "lb_id":          row["lb_id"],
            "format":         fmt,
            "metric":         row["metric"],
            "input_hash":     hash(json.dumps(msgs, sort_keys=True)),
            "raw_response":   raw,
            "think_trace":    think_trace,
            "predicted":      pred,
            "gold":           gold,
            "finish_reason":  finish,
            "usage":          usage,
            "latency_s":      latency_s,
            "metadata":       row.get("metadata"),
            "error":          None,
        }
    except Exception as e:
        return {
            "lb_id": row["lb_id"], "format": fmt, "metric": row["metric"],
            "input_hash": None, "raw_response": None, "think_trace": None,
            "predicted": None, "gold": gold,
            "finish_reason": "error", "usage": None,
            "latency_s": round(time.time() - t0, 2),
            "metadata": row.get("metadata"),
            "error": str(e),
        }


# ── Run one task file ─────────────────────────────────────────
def run_task(client, task_id, path, model_name, enable_thinking, limit, workers):
    if not path.exists():
        print(f"  [SKIP] {path} not found — run build_benchmark.py first")
        return

    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if limit:
        rows = rows[:limit]

    fmt = rows[0]["format"] if rows else "?"
    max_tokens = MAX_TOKENS_THINKING if enable_thinking else MAX_TOKENS_DEFAULT

    print(f"\n  Running LB-NEW-{task_id}: {len(rows)} prompts, thinking={enable_thinking}, max_tokens={max_tokens}")
    out_path = OUT / f"lb_new_{task_id}_results.jsonl"
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("input_hash"):
                    done_ids.add(r["input_hash"])
        print(f"  Resuming — {len(done_ids)} rows already done")

    to_run = [r for r in rows if hash(json.dumps(r["messages"][:-1], sort_keys=True)) not in done_ids]
    print(f"  To run: {len(to_run)}")

    with open(out_path, "a") as fout:
        with ThreadPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as ex:
            futs = {ex.submit(call_model, client, row, model_name, enable_thinking, max_tokens): row
                    for row in to_run}
            done = 0
            for fut in as_completed(futs):
                result = fut.result()
                fout.write(json.dumps(result) + "\n")
                fout.flush()
                done += 1
                pred  = result.get("predicted", "?")
                gold  = result.get("gold", "?")
                ok    = "✓" if pred == gold else "✗"
                if done % 10 == 0 or done <= 5:
                    err = str(result.get('error') or '')[:30]
                    print(f"    [{done}/{len(to_run)}] {ok} pred={pred!r:20s} gold={gold!r:15s} err={err}")

    print(f"  Results saved to {out_path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",    default="all", choices=["all","01","02","03"])
    parser.add_argument("--think",   action="store_true",  help="Enable chain-of-thought")
    parser.add_argument("--no-think",action="store_true",  help="Explicitly disable thinking")
    parser.add_argument("--limit",   type=int, default=None, help="Max rows per task (for quick test)")
    parser.add_argument("--workers", type=int, default=6,    help="Concurrent requests (max 8)")
    args = parser.parse_args()

    enable_thinking = True if args.think else (False if args.no_think else None)

    try:
        from openai import OpenAI
    except ImportError:
        print("ERROR: openai package not installed. Run: pip install openai")
        return

    print("Finding working endpoint...")
    client, model_name = get_working_client()
    print(f"Using model: {model_name}")

    task_ids = list(TASKS.keys()) if args.task == "all" else [args.task]
    for tid in task_ids:
        run_task(client, tid, TASKS[tid], model_name, enable_thinking, args.limit, args.workers)

    print("\nDone! Next: python3 score_results.py")


if __name__ == "__main__":
    main()
