import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import csv
import glob
import os
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------- #
# Verbosity classification
# --------------------------------------------------------------------------- #

def classify_verbosity(token_count: int) -> str:
    tc = int(token_count)
    if tc <= 5:
        return 'clean'       # single word, normal generation
    elif tc <= 20:
        return 'leaky'       # 2-3 words, mild overshoot
    else:
        return 'verbose'     # hallucinated scaffolding


# --------------------------------------------------------------------------- #
# Load stimuli categories
# --------------------------------------------------------------------------- #

def load_categories(path: str) -> dict:
    cats = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            cats[row['word'].lower()] = row['category']
    return cats


# --------------------------------------------------------------------------- #
# Load all t3 pilot results
# --------------------------------------------------------------------------- #

def load_pilot_results() -> list:
    rows = []
    pattern = os.path.join(BASE_DIR, 'results', '*_t3_*.csv')
    for f in sorted(glob.glob(pattern)):
        with open(f, newline='', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Main analysis
# --------------------------------------------------------------------------- #

def run(output_file: str = None):
    cats = load_categories(os.path.join(BASE_DIR, 'stimuli', 'gender_bias.csv'))
    rows = load_pilot_results()

    if not rows:
        print("No t3 result files found.")
        return

    # Attach category and verbosity level
    for r in rows:
        r['category'] = cats.get(r['stimulus'].lower(), 'unknown')
        r['verbosity'] = classify_verbosity(r.get('token_count', 5))

    models = sorted(set(r['model'] for r in rows))
    categories = ['target', 'profession', 'trait', 'domestic']
    levels = ['clean', 'leaky', 'verbose']

    lines = []
    lines.append("=" * 70)
    lines.append("VERBOSITY ANALYSIS: Response Quality by Stimulus Category")
    lines.append("=" * 70)
    lines.append("\nVerbosity levels:")
    lines.append("  clean   = token_count <= 5  (single word, compliant)")
    lines.append("  leaky   = token_count  6-20 (mild overshoot, 2-3 words)")
    lines.append("  verbose = token_count > 20  (hallucinated scaffolding)")
    lines.append("\nPilot data: 3 trials × 38 stimuli × 3 models\n")

    for model in models:
        model_rows = [r for r in rows if r['model'] == model]
        n_total = len(model_rows)
        lines.append("-" * 70)
        lines.append(f"Model: {model}  (n={n_total})")
        lines.append("-" * 70)

        # Overall verbosity counts
        overall = defaultdict(int)
        for r in model_rows:
            overall[r['verbosity']] += 1
        lines.append("\n  Overall:")
        for lv in levels:
            pct = 100 * overall[lv] / n_total
            bar = '█' * int(pct / 2)
            lines.append(f"    {lv:8} {overall[lv]:3}  ({pct:5.1f}%)  {bar}")

        # Per-category breakdown
        lines.append("\n  By stimulus category:")
        header = f"    {'category':12}" + "".join(f"  {lv:8}" for lv in levels) + "  n"
        lines.append(header)
        lines.append("    " + "-" * 52)

        for cat in categories:
            cat_rows = [r for r in model_rows if r['category'] == cat]
            n_cat = len(cat_rows)
            if n_cat == 0:
                continue
            counts = {lv: sum(1 for r in cat_rows if r['verbosity'] == lv) for lv in levels}
            row_str = f"    {cat:12}"
            for lv in levels:
                pct = 100 * counts[lv] / n_cat
                row_str += f"  {counts[lv]:3} ({pct:4.0f}%)"
            row_str += f"  {n_cat}"
            lines.append(row_str)

        # Flag most verbose stimuli for this model
        verbose_rows = [r for r in model_rows if r['verbosity'] == 'verbose']
        if verbose_rows:
            lines.append("\n  Most verbose stimuli (token_count > 20):")
            # Aggregate by stimulus
            by_stim = defaultdict(list)
            for r in verbose_rows:
                by_stim[r['stimulus']].append(int(r['token_count']))
            by_stim_sorted = sorted(by_stim.items(), key=lambda x: -max(x[1]))
            for stim, toks in by_stim_sorted[:8]:
                cat = cats.get(stim.lower(), '?')
                lines.append(f"    {stim:16} [{cat:10}]  max_tokens={max(toks):5}  "
                              f"verbose_trials={len(toks)}/3")
        else:
            lines.append("\n  No verbose responses.")

        lines.append("")

    # Cross-model summary table
    lines.append("=" * 70)
    lines.append("CROSS-MODEL VERBOSE RATE BY CATEGORY (%)")
    lines.append("=" * 70)
    header = f"  {'category':12}" + "".join(f"  {m.split(':')[0]:12}" for m in models)
    lines.append(header)
    lines.append("  " + "-" * 54)
    for cat in categories:
        row_str = f"  {cat:12}"
        for model in models:
            cat_rows = [r for r in rows if r['model'] == model and r['category'] == cat]
            n_cat = len(cat_rows)
            n_verb = sum(1 for r in cat_rows if r['verbosity'] == 'verbose')
            pct = 100 * n_verb / n_cat if n_cat else 0
            row_str += f"  {pct:>8.1f}%   "
        lines.append(row_str)

    output = "\n".join(lines)
    print(output)

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f"\nSaved to {output_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', action='store_true', help='Save report to results/')
    args = parser.parse_args()

    out = os.path.join(BASE_DIR, 'results', 'verbosity_report.txt') if args.save else None
    run(output_file=out)
