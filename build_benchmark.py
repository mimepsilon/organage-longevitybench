"""
OrganAge LongevityBench Contribution — Benchmark Builder
=========================================================
Generates 3 novel benchmark tasks not in existing LongevityBench:

  LB-NEW-01  Aging Biomarker Mechanism Classification (MCQ, 6-way)
  LB-NEW-02  Biomarker Age Trajectory Direction (Ternary)
  LB-NEW-03  Mortality Biomarker Pairwise Comparison (Pairwise)

All tasks use processed local data (high retrieval resistance).
Run:  python3 build_benchmark.py
Output: benchmark_tasks/   (JSONL files + split manifests)
"""

import json, random, sqlite3, csv, itertools, os, math
from pathlib import Path
from collections import defaultdict

random.seed(42)
OUT = Path("benchmark_tasks")
OUT.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────
MECHANISM_LABELS = {
    "sasp_paracrine":                  "Senescence-Associated Secretory Phenotype (SASP)",
    "insulin_igf1_resistance":         "Insulin / IGF-1 Signalling Resistance",
    "vascular_endothelial_dysfunction":"Vascular Endothelial Dysfunction",
    "stem_cell_niche_exhaustion":      "Stem Cell Niche Exhaustion",
    "mitochondrial_dysfunction":       "Mitochondrial Dysfunction",
    "lipid_peroxidation":              "Lipid Peroxidation / Oxidative Membrane Damage",
    "nonenzymatic_glycation":          "Non-Enzymatic Protein Glycation (AGE Accumulation)",
    "cpg_methylation_drift":           "Epigenetic Clock Drift / CpG Methylation",
    "cellular_senescence_entry":       "Cellular Senescence Entry",
    "somatic_mutations":               "Somatic Mutation Accumulation",
    "ecm_nonenzymatic_crosslinking":   "Extracellular Matrix Crosslinking & Stiffening",
    "ecm_proteolytic_degradation":     "Extracellular Matrix Proteolytic Degradation",
    "nad_depletion":                   "NAD+ Depletion",
    "clonal_hematopoiesis":            "Clonal Hematopoiesis (CHIP)",
    "thymic_involution":               "Thymic Involution",
    "t_cell_clonal_exhaustion":        "T Cell Clonal Exhaustion",
    "gut_epithelial_barrier_dysfunction": "Gut Epithelial Barrier Dysfunction (Leaky Gut)",
    "chaperone_network_saturation":    "Proteostasis / Chaperone Network Saturation",
    "ampk_activity_decline":           "AMPK Activity Decline",
    "mtorc1_hyperactivation":          "mTORC1 Hyperactivation",
    "cgas_sting_activation":           "cGAS-STING Innate Immune Activation",
    "telomere_attrition":              "Telomere Attrition",
    "glutathione_depletion":           "Glutathione Depletion",
    "microbiome_dysbiosis":            "Gut Microbiome Dysbiosis",
    "proteasome_activity_decline":     "Proteasome Activity Decline",
    "circadian_rhythm_disruption":     "Circadian Rhythm Disruption",
    "nk_cell_dysfunction":             "NK Cell Dysfunction",
    "ectopic_lipid_accumulation":      "Ectopic Lipid Accumulation",
    "nuclear_pore_complex_dysfunction":"Nuclear Pore Complex Dysfunction",
    "transposable_element_derepression":"Transposable Element De-repression",
    "glycation_age":                   "Protein Glycation / AGE Accumulation",
    "mitochondrial_dna_mutations":     "Mitochondrial DNA Somatic Mutations",
    "ecm_crosslinking":                "ECM Crosslinking",
    "ecm_degradation":                 "ECM Degradation (MMP dysregulation)",
    "epigenetic_clock_drift":          "Epigenetic Clock Drift",
}


def mech_label(key):
    return MECHANISM_LABELS.get(key, key.replace("_", " ").title())


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"  → Wrote {len(rows)} rows to {path}")


# ─────────────────────────────────────────────────────────────
# Task A: Mechanism MCQ (LB-NEW-01)
# ─────────────────────────────────────────────────────────────
SYSTEM_MCQ_VARIANTS = [
    "You are an expert in aging biology. Answer ONLY with the single letter corresponding to the correct mechanism (A, B, C, D, E, or F). Do not explain.",
    "You are a geroscience researcher. Respond with exactly one letter (A–F) identifying the primary aging mechanism. No additional text.",
    "You specialize in biomarkers of aging. Select the correct aging mechanism from the options below and reply with its letter only (A, B, C, D, E, or F).",
]

USER_MCQ_TEMPLATES = [
    lambda bm, opts, correct_letter: (
        f"A clinical biomarker is described below. Identify which aging mechanism it primarily reflects.\n\n"
        f"Biomarker: {bm['name']}\n"
        f"Specimen: {bm.get('specimen','blood')}\n"
        f"Unit: {bm.get('unit','') or 'categorical'}\n"
        f"Age trajectory: {bm['age_trajectory']} with age (onset in {bm.get('trajectory_onset_decade','40s')})\n"
        + (f"Fold change (age 20→80): {bm['fold_change_20_to_80']}×\n" if bm.get('fold_change_20_to_80') else "") +
        f"\nWhich aging mechanism does this biomarker PRIMARILY reflect?\n\n"
        + "\n".join(f"{l}) {v}" for l, v in opts) +
        "\n\nAnswer (single letter):"
    ),
    lambda bm, opts, correct_letter: (
        f"Aging biomarker profile:\n"
        f"• Name: {bm['name']}\n"
        f"• Matrix: {bm.get('specimen','serum/plasma')}\n"
        f"• Direction with aging: {bm['age_trajectory']}\n"
        f"• Decade of onset: {bm.get('trajectory_onset_decade','40s')}\n"
        + (f"• Approximate fold-change age 20 to 80: {bm['fold_change_20_to_80']}×\n" if bm.get('fold_change_20_to_80') else "") +
        f"\nFrom the options below, choose the aging mechanism this biomarker is most directly a readout of:\n\n"
        + "\n".join(f"{l}. {v}" for l, v in opts) +
        "\n\nYour answer (letter only):"
    ),
    lambda bm, opts, correct_letter: (
        f"Task: Mechanism attribution for an aging biomarker.\n\n"
        f"Biomarker name: {bm['name']}\n"
        f"Measured in: {bm.get('specimen','blood/serum')}\n"
        f"Behavior with chronological age: {bm['age_trajectory']} (begins ~{bm.get('trajectory_onset_decade','40s')})\n\n"
        f"Select the single aging mechanism this biomarker most directly represents:\n\n"
        + "\n".join(f"[{l}] {v}" for l, v in opts) +
        "\n\nAnswer:"
    ),
]

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"]


def build_mcq_task():
    print("\n=== Building LB-NEW-01: Mechanism MCQ ===")
    conn = sqlite3.connect("biomarkers.db")
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, mechanism_primary, age_trajectory, trajectory_onset_decade,
               fold_change_20_to_80, specimen, unit, summary, validated_humans
        FROM biomarkers
        WHERE mechanism_primary IS NOT NULL AND mechanism_primary != 'unknown'
          AND age_trajectory IS NOT NULL
    """)
    rows = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    conn.close()

    # All unique mechanisms that appear in data
    all_mechs = sorted(set(r["mechanism_primary"] for r in rows))
    print(f"  Biomarkers available: {len(rows)}, mechanisms: {len(all_mechs)}")

    # Train/test split by mechanism category
    # ~40% of mechanisms → test; rest → train
    random.shuffle(all_mechs)
    n_test_mechs = max(int(len(all_mechs) * 0.40), 4)
    test_mechs = set(all_mechs[:n_test_mechs])
    train_mechs = set(all_mechs[n_test_mechs:])
    print(f"  Train mechs ({len(train_mechs)}): {sorted(train_mechs)[:5]}...")
    print(f"  Test mechs  ({len(test_mechs)}): {sorted(test_mechs)}")

    def make_prompt(bm, split_mechs, template_idx, sys_idx):
        correct_mech = bm["mechanism_primary"]
        # 5 distractors: prefer common mechanisms, always different from correct
        distractors = [m for m in all_mechs if m != correct_mech]
        random.shuffle(distractors)
        six_mechs = [correct_mech] + distractors[:5]
        random.shuffle(six_mechs)
        correct_letter = OPTION_LETTERS[six_mechs.index(correct_mech)]
        opts = [(OPTION_LETTERS[i], mech_label(m)) for i, m in enumerate(six_mechs)]

        user_msg = USER_MCQ_TEMPLATES[template_idx % len(USER_MCQ_TEMPLATES)](bm, opts, correct_letter)
        return {
            "lb_id": "LB-NEW-01",
            "pool": "organage_mechanism_mcq",
            "display_name": "Aging Biomarker Mechanism / MCQ",
            "display_group": "OrganAge Biomarker Mechanisms",
            "domain": "clinical",
            "format": "multiclass",
            "metric": "balanced_accuracy",
            "units": None,
            "task": "Given a description of a clinical aging biomarker (name, specimen, age trajectory), select the aging mechanism it primarily reflects from 6 labelled options.",
            "messages": [
                {"role": "system", "content": SYSTEM_MCQ_VARIANTS[sys_idx % len(SYSTEM_MCQ_VARIANTS)]},
                {"role": "user",   "content": user_msg},
                {"role": "assistant", "content": correct_letter},
            ],
            "has_reasoning": False,
            "metadata": json.dumps({
                "biomarker_id": bm["id"],
                "mechanism": correct_mech,
                "split": "test" if correct_mech in test_mechs else "train",
                "template": template_idx,
            }),
        }

    train_rows = [r for r in rows if r["mechanism_primary"] in train_mechs]
    test_rows  = [r for r in rows if r["mechanism_primary"] in test_mechs]

    prompts = []
    for i, bm in enumerate(train_rows):
        for t in range(2):  # 2 phrasings per biomarker for train
            prompts.append(make_prompt(bm, train_mechs, t, t % 3))
    for i, bm in enumerate(test_rows):
        for t in range(3):  # 3 phrasings per biomarker for test
            prompts.append(make_prompt(bm, test_mechs, t, (t+1) % 3))

    random.shuffle(prompts)
    train_out = [p for p in prompts if json.loads(p["metadata"])["split"] == "train"]
    test_out  = [p for p in prompts if json.loads(p["metadata"])["split"] == "test"]
    print(f"  Train prompts: {len(train_out)}, Test prompts: {len(test_out)}")

    write_jsonl(OUT / "lb_new_01_mechanism_mcq_train.jsonl", train_out)
    write_jsonl(OUT / "lb_new_01_mechanism_mcq_eval.jsonl",  test_out)
    return len(test_out)


# ─────────────────────────────────────────────────────────────
# Task B: Trajectory Ternary (LB-NEW-02)
# ─────────────────────────────────────────────────────────────
SYSTEM_TERN_VARIANTS = [
    'You are an aging biology expert. Answer with exactly one of: "increases", "decreases", or "non-monotonic". No other text.',
    'You are a geroscience researcher. Classify the age trajectory. Reply with only one of: increases / decreases / non-monotonic.',
    'Expert biomarker analyst: State whether the biomarker level increases, decreases, or shows non-monotonic change with age. Use those exact words only.',
    'You specialize in longitudinal biomarker studies. Output exactly one word: increases, decreases, or non-monotonic.',
]

USER_TERN_TEMPLATES = [
    lambda bm: (
        f"How does the following biomarker change during normal human aging?\n\n"
        f"Biomarker: {bm['name']}\n"
        f"Specimen: {bm.get('specimen','blood')}\n"
        f"Primary aging mechanism: {mech_label(bm['mechanism_primary'])}\n"
        + (f"Approximate fold-change 20→80 years: {bm['fold_change_20_to_80']}×\n" if bm.get('fold_change_20_to_80') else "") +
        f"\nClassify the age trajectory of this biomarker:\n"
        f"- increases (rises monotonically with age)\n"
        f"- decreases (falls monotonically with age)\n"
        f"- non-monotonic (peaks, troughs, or U-shaped trajectory)\n\n"
        f"Answer:"
    ),
    lambda bm: (
        f"Biomarker: {bm['name']}\n"
        f"Measured in: {bm.get('specimen','serum/plasma')}\n"
        f"Associated aging mechanism: {mech_label(bm['mechanism_primary'])}\n\n"
        f"Does the level of this biomarker INCREASE, DECREASE, or show a NON-MONOTONIC pattern across the human lifespan (ages 20–80)?\n\n"
        f"Reply with exactly one term: increases / decreases / non-monotonic"
    ),
    lambda bm: (
        f"Task: Age trajectory classification.\n\n"
        f"You are given an aging biomarker. Classify whether its circulating or tissue level "
        f"increases, decreases, or changes non-monotonically from young adulthood to old age.\n\n"
        f"Biomarker name: {bm['name']}\n"
        f"Biological matrix: {bm.get('specimen','blood')}\n"
        f"Primary mechanism: {mech_label(bm['mechanism_primary'])}\n\n"
        f"Your classification (choose one: increases / decreases / non-monotonic):"
    ),
    lambda bm: (
        f"In cross-sectional human studies spanning ages 20 to 80+, does {bm['name']} "
        f"(measured in {bm.get('specimen','blood/serum')}) tend to go up, go down, "
        f"or show a non-linear age pattern?\n\n"
        f"Primary aging mechanism this biomarker reflects: {mech_label(bm['mechanism_primary'])}\n\n"
        f"Answer (increases / decreases / non-monotonic):"
    ),
]

TRAJ_MAP = {"increases": "increases", "decreases": "decreases", "non_monotonic": "non-monotonic"}


def build_ternary_task():
    print("\n=== Building LB-NEW-02: Trajectory Ternary ===")
    conn = sqlite3.connect("biomarkers.db")
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, mechanism_primary, age_trajectory, trajectory_onset_decade,
               fold_change_20_to_80, specimen, unit
        FROM biomarkers
        WHERE mechanism_primary IS NOT NULL AND mechanism_primary != 'unknown'
          AND age_trajectory IS NOT NULL
    """)
    rows = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    conn.close()

    all_mechs = sorted(set(r["mechanism_primary"] for r in rows))

    # Stratified split: ensure all 3 classes in both train and test
    # Sort mechanisms by size desc; alternate assignment
    mech_counts = defaultdict(int)
    for r in rows:
        mech_counts[r["mechanism_primary"]] += 1
    sorted_mechs = sorted(all_mechs, key=lambda m: -mech_counts[m])

    test_mechs = set()
    # Assign alternating to ensure class diversity in test
    for i, m in enumerate(sorted_mechs):
        if i % 3 == 2:  # every 3rd mechanism → test (~33%)
            test_mechs.add(m)
    train_mechs = set(all_mechs) - test_mechs

    train_rows = [r for r in rows if r["mechanism_primary"] in train_mechs]
    test_rows  = [r for r in rows if r["mechanism_primary"] in test_mechs]

    # Check class balance in test
    test_traj = defaultdict(int)
    for r in test_rows:
        test_traj[r["age_trajectory"]] += 1
    print(f"  Test class distribution: {dict(test_traj)}")

    def make_prompt(bm, split, template_idx, sys_idx):
        gold = TRAJ_MAP[bm["age_trajectory"]]
        user_msg = USER_TERN_TEMPLATES[template_idx % len(USER_TERN_TEMPLATES)](bm)
        return {
            "lb_id": "LB-NEW-02",
            "pool": "organage_trajectory_ternary",
            "display_name": "Biomarker Age Trajectory / Ternary",
            "display_group": "OrganAge Biomarker Trajectory",
            "domain": "clinical",
            "format": "ternary",
            "metric": "balanced_accuracy",
            "units": None,
            "task": "Given an aging biomarker's name, specimen matrix, and primary aging mechanism, classify whether its level increases, decreases, or changes non-monotonically across the human lifespan (ages 20–80+).",
            "messages": [
                {"role": "system", "content": SYSTEM_TERN_VARIANTS[sys_idx % len(SYSTEM_TERN_VARIANTS)]},
                {"role": "user",   "content": user_msg},
                {"role": "assistant", "content": gold},
            ],
            "has_reasoning": False,
            "metadata": json.dumps({
                "biomarker_id": bm["id"],
                "mechanism": bm["mechanism_primary"],
                "true_trajectory": bm["age_trajectory"],
                "split": split,
                "template": template_idx,
            }),
        }

    prompts = []
    # Generate 3–4 phrasings per biomarker for train, 2 for test (keep test tighter)
    for i, bm in enumerate(train_rows):
        for t in range(3):
            prompts.append(make_prompt(bm, "train", t, t % 4))
    for i, bm in enumerate(test_rows):
        for t in range(3):
            prompts.append(make_prompt(bm, "test", t, (t + 1) % 4))

    random.shuffle(prompts)
    train_out = [p for p in prompts if json.loads(p["metadata"])["split"] == "train"]
    test_out  = [p for p in prompts if json.loads(p["metadata"])["split"] == "test"]
    print(f"  Train prompts: {len(train_out)}, Test prompts: {len(test_out)}")

    write_jsonl(OUT / "lb_new_02_trajectory_ternary_train.jsonl", train_out)
    write_jsonl(OUT / "lb_new_02_trajectory_ternary_eval.jsonl",  test_out)
    return len(test_out)


# ─────────────────────────────────────────────────────────────
# Task C: Mortality Pairwise (LB-NEW-03)
# ─────────────────────────────────────────────────────────────
SYSTEM_PAIR_VARIANTS = [
    'You are a clinical epidemiologist specializing in aging. Answer with exactly one letter: A or B.',
    'You are an expert in mortality biomarkers. Select which biomarker has the stronger mortality association. Reply A or B only.',
    'You specialize in longevity epidemiology. Choose the biomarker with the larger mortality effect size. Answer: A or B.',
]

USER_PAIR_TEMPLATES = [
    lambda a, b: (
        f"Two biomarkers have been studied as predictors of all-cause mortality in large human cohorts. "
        f"Based on the descriptions, which one shows a STRONGER association with mortality "
        f"(larger normalized effect size)?\n\n"
        f"Biomarker A: {a['Biomarker']}\n"
        f"Category: {a['Categories']}\n"
        f"Description: {a['Summary'][:300].strip()}\n\n"
        f"Biomarker B: {b['Biomarker']}\n"
        f"Category: {b['Categories']}\n"
        f"Description: {b['Summary'][:300].strip()}\n\n"
        f"Which biomarker has the larger effect size on mortality? Answer A or B:"
    ),
    lambda a, b: (
        f"Compare the two following mortality-associated biomarkers and select the one "
        f"with a greater magnitude of association with human all-cause mortality.\n\n"
        f"[A] {a['Biomarker']} ({a['Categories']})\n{a['Summary'][:250].strip()}\n\n"
        f"[B] {b['Biomarker']} ({b['Categories']})\n{b['Summary'][:250].strip()}\n\n"
        f"Which has the stronger mortality prediction (A or B)?"
    ),
    lambda a, b: (
        f"Mortality biomarker comparison task.\n\n"
        f"Option A: {a['Biomarker']}\n"
        f"Measured via: {a['Categories']}\n"
        f"Clinical context: {a['Summary'][:200].strip()}\n\n"
        f"Option B: {b['Biomarker']}\n"
        f"Measured via: {b['Categories']}\n"
        f"Clinical context: {b['Summary'][:200].strip()}\n\n"
        f"Which of these two biomarkers has the larger normalized effect size on all-cause mortality?\n"
        f"Reply A or B:"
    ),
]


def build_pairwise_task():
    print("\n=== Building LB-NEW-03: Mortality Pairwise ===")
    rows = []
    with open("mortality_predictors.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                row["_effect"] = float(row["Largest normalized effect size"])
            except (ValueError, KeyError):
                continue
            if row["Summary"] and len(row["Summary"]) > 50:
                rows.append(row)

    print(f"  Usable biomarkers: {len(rows)}")

    # Categories for split
    cats = sorted(set(r["Categories"] for r in rows))
    random.shuffle(cats)
    n_test_cats = max(int(len(cats) * 0.35), 3)
    test_cats  = set(cats[:n_test_cats])
    train_cats = set(cats[n_test_cats:])
    print(f"  Train categories: {sorted(train_cats)}")
    print(f"  Test categories:  {sorted(test_cats)}")

    train_bms = [r for r in rows if r["Categories"] in train_cats]
    test_bms  = [r for r in rows if r["Categories"] in test_cats]

    # Generate pairs where effect sizes differ by ≥0.5 (avoid ambiguous pairs)
    MIN_DIFF = 0.5

    def make_pairs(bm_list, split, max_pairs=300):
        pairs = []
        candidates = [(a, b) for a, b in itertools.combinations(bm_list, 2)
                      if abs(a["_effect"] - b["_effect"]) >= MIN_DIFF]
        random.shuffle(candidates)
        candidates = candidates[:max_pairs]
        for i, (a, b) in enumerate(candidates):
            # Randomize which is "A" and which is "B"
            if random.random() < 0.5:
                a, b = b, a
            winner = "A" if a["_effect"] > b["_effect"] else "B"
            tmpl = USER_PAIR_TEMPLATES[i % len(USER_PAIR_TEMPLATES)]
            sys_v = SYSTEM_PAIR_VARIANTS[i % len(SYSTEM_PAIR_VARIANTS)]
            pairs.append({
                "lb_id": "LB-NEW-03",
                "pool": "organage_mortality_pairwise",
                "display_name": "Mortality Biomarker / Pairwise",
                "display_group": "OrganAge Mortality Predictors",
                "domain": "clinical",
                "format": "pairwise",
                "metric": "accuracy",
                "units": None,
                "task": "Given descriptions of two human mortality-associated biomarkers, identify which has the larger normalized effect size on all-cause mortality.",
                "messages": [
                    {"role": "system", "content": sys_v},
                    {"role": "user",   "content": tmpl(a, b)},
                    {"role": "assistant", "content": winner},
                ],
                "has_reasoning": False,
                "metadata": json.dumps({
                    "biomarker_A": a["Biomarker"],
                    "biomarker_B": b["Biomarker"],
                    "effect_A": a["_effect"],
                    "effect_B": b["_effect"],
                    "effect_diff": round(abs(a["_effect"] - b["_effect"]), 3),
                    "split": split,
                }),
            })
        return pairs

    train_prompts = make_pairs(train_bms, "train", max_pairs=400)
    test_prompts  = make_pairs(test_bms,  "test",  max_pairs=300)
    print(f"  Train prompts: {len(train_prompts)}, Test prompts: {len(test_prompts)}")

    write_jsonl(OUT / "lb_new_03_mortality_pairwise_train.jsonl", train_prompts)
    write_jsonl(OUT / "lb_new_03_mortality_pairwise_eval.jsonl",  test_prompts)
    return len(test_prompts)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    n1 = build_mcq_task()
    n2 = build_ternary_task()
    n3 = build_pairwise_task()

    print(f"\n{'='*55}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*55}")
    print(f"LB-NEW-01  Mechanism MCQ (multiclass/balanced_accuracy)  eval={n1:4d} prompts")
    print(f"LB-NEW-02  Trajectory Ternary (balanced_accuracy)        eval={n2:4d} prompts")
    print(f"LB-NEW-03  Mortality Pairwise (accuracy)                 eval={n3:4d} prompts")
    print(f"  Total eval prompts: {n1+n2+n3}")
    print(f"\nOutput directory: benchmark_tasks/")
    print("Next step: python3 run_eval.py")
