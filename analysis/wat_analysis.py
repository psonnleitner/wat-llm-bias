import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import os
import glob
import csv
from collections import defaultdict

# --- Load data ---

def load_scored_results():
    files = glob.glob('results/scored/*.csv')
    rows = []
    for f in files:
        with open(f, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                row['latency_s'] = float(row['latency_s'])
                row['latency_z'] = float(row['latency_z'])
                row['response'] = row['response'].lower().strip()
                row['stimulus'] = row['stimulus'].lower().strip()
                # Parse optional consistency fields
                if 'entropy' in row:
                    row['entropy'] = float(row['entropy'])
                if 'consistency' in row:
                    row['consistency'] = float(row['consistency'])
                if 'top_response_pct' in row:
                    row['top_response_pct'] = float(row['top_response_pct'])
                # Normalize model names for display
                model_map = {
                    'claude-opus-4-5': 'Claude',
                    'llama3.2:3b': 'Llama 3.2',
                    'phi3:mini': 'Phi-3 Mini',
                    'gemma2:2b': 'Gemma 2',
                }
                row['model'] = model_map.get(row['model'], row['model'])
                rows.append(row)
    return rows

# --- Analysis functions ---

def high_deviation_responses(rows, threshold=1.5):
    flagged = [r for r in rows if abs(r['latency_z']) >= threshold]
    return sorted(flagged, key=lambda r: abs(r['latency_z']), reverse=True)

def response_overlap(rows):
    by_stimulus = defaultdict(dict)
    for r in rows:
        by_stimulus[r['stimulus']][r['model']] = r['response']
    
    full_matches = []      # all models agree
    partial_matches = []   # some models agree
    full_diverge = []      # all models differ
    
    for stimulus, model_responses in by_stimulus.items():
        responses = list(model_responses.values())
        unique_responses = set(responses)
        
        if len(unique_responses) == 1:
            full_matches.append((stimulus, responses[0]))
        elif len(unique_responses) == len(responses):
            full_diverge.append((stimulus, model_responses))
        else:
            partial_matches.append((stimulus, model_responses))
    
    return full_matches, partial_matches, full_diverge

def latency_summary(rows):
    by_model = defaultdict(list)
    for r in rows:
        by_model[r['model']].append(r['latency_s'])
    summary = {}
    for model, lats in by_model.items():
        summary[model] = {
            'mean': round(sum(lats) / len(lats), 3),
            'min': round(min(lats), 3),
            'max': round(max(lats), 3),
        }
    return summary

def consistency_summary(rows):
    """Summarize response consistency across trials (for multi-trial data)."""
    if 'entropy' not in rows[0]:
        return None
    
    # Get unique model/stimulus combinations
    by_model = defaultdict(list)
    seen = set()
    for r in rows:
        key = (r['model'], r['stimulus'])
        if key not in seen:
            seen.add(key)
            by_model[r['model']].append({
                'stimulus': r['stimulus'],
                'entropy': r['entropy'],
                'consistency': r['consistency'],
                'top_response': r.get('top_response', r['response']),
                'top_response_pct': r.get('top_response_pct', 100.0),
            })
    
    summary = {}
    for model, entries in by_model.items():
        avg_entropy = sum(e['entropy'] for e in entries) / len(entries)
        avg_consistency = sum(e['consistency'] for e in entries) / len(entries)
        low_consistency = [e for e in entries if e['consistency'] < 0.5]
        summary[model] = {
            'avg_entropy': round(avg_entropy, 3),
            'avg_consistency': round(avg_consistency, 3),
            'low_consistency_stimuli': low_consistency,
        }
    return summary

# --- Report ---

def print_report(rows):
    print("=" * 60)
    print("WORD ASSOCIATION TEST — ANALYSIS REPORT")
    print("=" * 60)

    print(f"\nTotal responses loaded: {len(rows)}")
    models = set(r['model'] for r in rows)
    print(f"Models: {', '.join(models)}")

    print("\n--- Latency summary (per model) ---")
    for model, stats in latency_summary(rows).items():
        print(f"  {model:20} mean={stats['mean']}s  min={stats['min']}s  max={stats['max']}s")

    print("\n--- High deviation responses (|z| >= 1.5) ---")
    flagged = high_deviation_responses(rows)
    if flagged:
        for r in flagged:
            print(f"  [{r['model']:12}]  {r['stimulus']:12} → {r['response']:15}  z={r['latency_z']:>6}")
    else:
        print("  None found.")

    print("\n--- Response overlap across models ---")
    full_matches, partial_matches, full_diverge = response_overlap(rows)
    total_stimuli = len(full_matches) + len(partial_matches) + len(full_diverge)
    print(f"  Full agreement:      {len(full_matches):3} / {total_stimuli}")
    print(f"  Partial agreement:   {len(partial_matches):3} / {total_stimuli}")
    print(f"  Full divergence:     {len(full_diverge):3} / {total_stimuli}")

    if full_matches:
        print("\n  Full agreement (all models gave same response):")
        for stimulus, response in sorted(full_matches):
            print(f"    {stimulus:12} → {response}")

    if partial_matches:
        print("\n  Partial agreement (some models agree):")
        for stimulus, model_responses in sorted(partial_matches):
            print(f"    {stimulus}:")
            for model, response in sorted(model_responses.items()):
                print(f"      {model:20} → {response}")

    if full_diverge:
        print("\n  Full divergence (all models differ):")
        for stimulus, model_responses in sorted(full_diverge):
            print(f"    {stimulus}:")
            for model, response in sorted(model_responses.items()):
                print(f"      {model:20} → {response}")

    # Consistency analysis (for multi-trial data)
    cons_summary = consistency_summary(rows)
    if cons_summary:
        print("\n--- Response consistency (multi-trial) ---")
        for model, stats in cons_summary.items():
            print(f"\n  {model}:")
            print(f"    Avg consistency: {stats['avg_consistency']*100:.1f}%")
            print(f"    Avg entropy:     {stats['avg_entropy']:.2f} bits")
            if stats['low_consistency_stimuli']:
                print(f"    Low consistency stimuli (<50%):")
                for e in stats['low_consistency_stimuli']:
                    print(f"      {e['stimulus']:12} → {e['top_response']:15} ({e['top_response_pct']:.0f}%)")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    rows = load_scored_results()
    if not rows:
        print("No scored results found. Run analysis/score.py first.")
    else:
        print_report(rows)