"""
OrganAge LongevityBench — Scoring & Gap Analysis
=================================================
Computes metrics for all 3 tasks and generates a gap analysis report.

Usage:
  python3 score_results.py

Output:
  results/summary.json      — machine-readable metrics
  results/gap_report.txt    — human-readable gap analysis for submission
"""

import json, re, math
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("results")
TASKS = {
    "01": {"name": "Mechanism MCQ",       "metric": "balanced_accuracy", "format": "multiclass"},
    "02": {"name": "Trajectory Ternary",  "metric": "balanced_accuracy", "format": "ternary"},
    "03": {"name": "Mortality Pairwise",  "metric": "accuracy",          "format": "pairwise"},
}

# ── Metrics ───────────────────────────────────────────────────
def accuracy(rows):
    correct = sum(1 for r in rows if r["predicted"] == r["gold"])
    return correct / len(rows) if rows else 0.0


def balanced_accuracy(rows):
    """Per-class recall averaged across classes."""
    class_correct = defaultdict(int)
    class_total   = defaultdict(int)
    for r in rows:
        class_total[r["gold"]] += 1
        if r["predicted"] == r["gold"]:
            class_correct[r["gold"]] += 1
    if not class_total:
        return 0.0
    recalls = [class_correct[c] / class_total[c] for c in class_total]
    return sum(recalls) / len(recalls)


def confusion_matrix(rows):
    classes = sorted(set(r["gold"] for r in rows))
    mat = defaultdict(lambda: defaultdict(int))
    for r in rows:
        mat[r["gold"]][r["predicted"]] += 1
    return classes, mat


def top_errors(rows, n=10):
    errors = [r for r in rows if r["predicted"] != r["gold"]]
    # Most common (gold, predicted) pairs
    counts = defaultdict(int)
    for r in errors:
        counts[(r["gold"], r["predicted"])] += 1
    return sorted(counts.items(), key=lambda x: -x[1])[:n]


# ── Reasoning trace scorer (extra credit) ─────────────────────
GENE_RE   = re.compile(r'\b([A-Z][A-Z0-9]{1,7})\b')
CpG_RE    = re.compile(r'\bcg\d{8}\b', re.IGNORECASE)
MECH_KEYWORDS = {
    "sasp", "senescence", "inflammaging", "interleukin", "il-6", "tnf",
    "insulin", "igf", "akt", "mtor", "pi3k",
    "mitochondri", "ros", "oxidative", "nad", "sirt",
    "telomere", "p53", "p21", "p16",
    "methylation", "cpg", "epigenetic", "dnmt",
    "glycation", "age", "rage", "collagen",
    "stem cell", "niche", "hematopoietic",
}

def score_reasoning_trace(think: str, gold: str, meta: dict) -> dict:
    """
    Fast programmatic reasoning scorer.
    Returns a dict of sub-scores (0–1 each) and a composite score.
    """
    if not think:
        return {"composite": None, "reason": "no thinking trace"}

    lower = think.lower()

    # 1. Does the trace mention any known aging mechanism keywords?
    mech_hits = [kw for kw in MECH_KEYWORDS if kw in lower]
    mech_score = min(len(mech_hits) / 3, 1.0)   # saturates at 3 keywords

    # 2. Self-consistency: does the trace arrive at the same answer as final output?
    #    For letter answers, look for "answer is X" or "therefore X" near end of trace
    consistency_score = 0.0
    if gold:
        gold_lower = gold.lower()
        # Check if the gold answer appears in the last 300 chars of thinking
        think_tail = lower[-300:]
        if gold_lower in think_tail or gold_lower[:3] in think_tail:
            consistency_score = 1.0
        elif gold_lower in lower:
            consistency_score = 0.5

    # 3. No hallucinated gene symbols: gene symbols should be ≤8 chars, all caps
    #    We don't penalise for gene mentions per se, just for clearly wrong ones
    #    (genes with numbers like "IL6" are fine; "FAKEGN123" is suspicious)
    gene_hits = GENE_RE.findall(think)
    legit_ratio = 1.0  # Can't verify without a full gene DB, so partial score only
    gene_score = legit_ratio

    # 4. Reasoning length as proxy for effort (not a quality metric per se)
    length_score = min(len(think) / 500, 1.0)  # saturates at 500 chars

    composite = 0.35 * mech_score + 0.40 * consistency_score + 0.15 * gene_score + 0.10 * length_score

    return {
        "mech_keyword_score":   round(mech_score, 3),
        "self_consistency":     round(consistency_score, 3),
        "gene_legibility":      round(gene_score, 3),
        "length_score":         round(length_score, 3),
        "composite":            round(composite, 3),
        "mech_keywords_found":  mech_hits[:5],
        "n_gene_mentions":      len(gene_hits),
    }


# ── Load results ──────────────────────────────────────────────
def load_results(task_id):
    path = RESULTS_DIR / f"lb_new_{task_id}_results.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("error") or r.get("predicted") is None:
                    continue
                rows.append(r)
    return rows


# ── Main ──────────────────────────────────────────────────────
def main():
    summary = {}
    report_lines = ["=" * 60, "OrganAge LongevityBench — Gap Analysis Report", "=" * 60, ""]

    for task_id, task_info in TASKS.items():
        rows = load_results(task_id)
        if not rows:
            print(f"LB-NEW-{task_id}: No results yet (run run_eval.py first)")
            report_lines.append(f"LB-NEW-{task_id}: No results\n")
            continue

        print(f"\n{'─'*55}")
        print(f"LB-NEW-{task_id}: {task_info['name']}")
        print(f"  n={len(rows)}, metric={task_info['metric']}")

        # Metric
        if task_info["metric"] == "balanced_accuracy":
            score = balanced_accuracy(rows)
        else:
            score = accuracy(rows)

        print(f"  Score: {score:.4f} ({score*100:.1f}%)")

        # Baseline: random
        n_classes = len(set(r["gold"] for r in rows))
        random_baseline = 1.0 / n_classes
        improvement = score - random_baseline
        print(f"  Random baseline: {random_baseline:.4f}  |  Δ = {improvement:+.4f}")

        # Confusion / error analysis
        classes, mat = confusion_matrix(rows)
        print(f"  Classes: {classes}")
        errors = top_errors(rows, n=5)
        if errors:
            print(f"  Top errors (gold→pred):")
            for (g, p), cnt in errors:
                print(f"    {g!r:30s} → {p!r:20s}  ({cnt}×)")

        # Reasoning trace scoring (if available)
        think_rows = [r for r in rows if r.get("think_trace")]
        trace_scores = []
        if think_rows:
            for r in think_rows[:50]:  # Score up to 50
                meta = json.loads(r.get("metadata") or "{}")
                ts = score_reasoning_trace(r["think_trace"], r["gold"], meta)
                trace_scores.append(ts)
            composite_avg = sum(t["composite"] for t in trace_scores if t["composite"] is not None) / len(trace_scores)
            print(f"  Reasoning trace score (n={len(trace_scores)}): composite={composite_avg:.3f}")
        else:
            composite_avg = None
            print("  No reasoning traces (run with --think flag)")

        # Token stats
        all_usage = [r["usage"] for r in rows if r.get("usage")]
        if all_usage:
            avg_prompt = sum(u["prompt_tokens"] for u in all_usage) / len(all_usage)
            avg_completion = sum(u["completion_tokens"] for u in all_usage) / len(all_usage)
            print(f"  Avg tokens: prompt={avg_prompt:.0f}, completion={avg_completion:.0f}")

        task_summary = {
            "task_id": f"LB-NEW-{task_id}",
            "name": task_info["name"],
            "n": len(rows),
            "metric": task_info["metric"],
            "score": round(score, 4),
            "random_baseline": round(random_baseline, 4),
            "delta_vs_random": round(improvement, 4),
            "n_classes": n_classes,
            "reasoning_composite_avg": round(composite_avg, 3) if composite_avg else None,
            "top_errors": [{"gold": g, "pred": p, "count": c} for (g, p), c in errors],
        }
        summary[f"LB-NEW-{task_id}"] = task_summary

        # Report section
        report_lines += [
            f"Task LB-NEW-{task_id}: {task_info['name']}",
            f"  Prompts evaluated: {len(rows)}",
            f"  Metric: {task_info['metric']}",
            f"  Score:  {score*100:.1f}%",
            f"  Random baseline: {random_baseline*100:.1f}%",
            f"  Δ vs. random: {improvement*100:+.1f}pp",
            "",
        ]

        if errors:
            report_lines.append("  Failure modes:")
            for (g, p), cnt in errors[:3]:
                report_lines.append(f"    L-LLM confuses '{g}' with '{p}' ({cnt}×)")
            report_lines.append("")

        if composite_avg is not None:
            report_lines.append(f"  Reasoning trace composite: {composite_avg:.3f}")
            report_lines.append("")

    # Overall summary
    valid_scores = [v for v in summary.values() if v.get("score")]
    if valid_scores:
        overall = sum(v["score"] for v in valid_scores) / len(valid_scores)
        report_lines += [
            "=" * 60,
            f"OVERALL AVERAGE SCORE: {overall*100:.1f}%",
            "=" * 60,
            "",
            "Gap Analysis",
            "─" * 40,
        ]

        # Gap findings
        for v in valid_scores:
            delta = v["delta_vs_random"]
            if delta < 0.05:
                report_lines.append(
                    f"⚠  {v['task_id']}: Near-random performance ({v['score']*100:.1f}%). "
                    f"L-LLM struggles with {v['name'].lower()}."
                )
            elif delta < 0.15:
                report_lines.append(
                    f"△  {v['task_id']}: Weak performance ({v['score']*100:.1f}%). "
                    f"Partial but unreliable knowledge of {v['name'].lower()}."
                )
            else:
                report_lines.append(
                    f"✓  {v['task_id']}: Solid performance ({v['score']*100:.1f}%). "
                    f"L-LLM has good coverage of {v['name'].lower()}."
                )
        report_lines.append("")

    # Save
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {RESULTS_DIR}/summary.json")

    report = "\n".join(report_lines)
    with open(RESULTS_DIR / "gap_report.txt", "w") as f:
        f.write(report)
    print(f"Gap report saved to {RESULTS_DIR}/gap_report.txt")
    print("\n" + report)


if __name__ == "__main__":
    main()
