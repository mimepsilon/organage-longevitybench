#!/bin/bash
# ============================================================
# OrganAge LongevityBench — ONE-COMMAND HACKATHON RUNNER
# Run this from: /path/to/hackathon/rag/
# ============================================================
set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   OrganAge LongevityBench Hackathon Pipeline         ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# Step 1: install deps
echo "📦 Step 1/5: Installing dependencies..."
pip install openai --quiet

# Step 2: build benchmark tasks
echo ""
echo "🏗  Step 2/5: Building benchmark tasks..."
python3 build_benchmark.py

# Step 3: quick sanity check on 5 rows per task
echo ""
echo "🔍 Step 3/5: Quick sanity check (5 rows per task)..."
export HF_TOKEN="YOUR_HF_TOKEN"
python3 run_eval.py --limit 5 --task all --workers 3

# Step 4: full evaluation (all tasks)
echo ""
echo "🚀 Step 4/5: Full evaluation (this takes ~10-20 min)..."
python3 run_eval.py --task all --workers 6

# Step 5: score and gap analysis
echo ""
echo "📊 Step 5/5: Scoring and gap analysis..."
python3 score_results.py

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   DONE! Check results/gap_report.txt                 ║"
echo "╚══════════════════════════════════════════════════════╝"
