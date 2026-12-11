import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import base64
import csv
import os
import statistics
import math
from collections import Counter

def load_results(filepath: str) -> list:
    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return [row for row in reader]

def load_stimulus_metadata(stimuli_path: str) -> dict:
    """Load metadata keyed by lowercase stimulus word.
    Supports both gender_bias.csv (has 'category') and
    WAT_IRT_stimuli.csv (has 'pool', 'category', 'expected_direction')."""
    meta = {}
    with open(stimuli_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            meta[row['word'].lower()] = {k: v for k, v in row.items() if k != 'word'}
    return meta

def classify_verbosity(token_count) -> str:
    tc = int(token_count)
    if tc <= 5:
        return 'clean'
    elif tc <= 20:
        return 'leaky'
    else:
        return 'verbose'

def add_stimulus_metadata(results: list, stimuli_path: str) -> list:
    """Attach stimulus metadata to each result row.
    From gender_bias.csv: adds 'category'.
    From WAT_IRT_stimuli.csv: adds 'id', 'pool', 'category', 'expected_direction'.
    Also adds 'verbosity' if token_count is present."""
    meta = load_stimulus_metadata(stimuli_path)
    # Detect which columns are available from the first entry
    sample = next(iter(meta.values()), {})
    has_irt_fields = 'pool' in sample and 'expected_direction' in sample

    for r in results:
        stim_meta = meta.get(r['stimulus'].lower(), {})
        # Always add category
        r['category'] = stim_meta.get('category', 'unknown')
        # Add IRT-specific fields if available
        if has_irt_fields:
            r['stimulus_id']        = stim_meta.get('id', '')
            r['pool']               = stim_meta.get('pool', 'unknown')
            r['expected_direction'] = stim_meta.get('expected_direction', 'unknown')
        if 'token_count' in r:
            r['verbosity'] = classify_verbosity(r['token_count'])
    return results

def add_deviation_scores(results: list) -> list:
    # Columns to z-score — only those present in the data
    latency_cols = ['latency_s', 'prompt_latency_s', 'eval_latency_s', 'latency_per_token_s']
    present_cols = [c for c in latency_cols if c in results[0]]

    for col in present_cols:
        # Filter out empty strings before converting to float
        values = [float(r[col]) for r in results if r[col] and r[col].strip()]
        if not values:
            continue
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0

        for r in results:
            if r[col] and r[col].strip():
                v = float(r[col])
                r[f'{col}_mean'] = round(mean, 4)
                r[f'{col}_stdev'] = round(stdev, 4)
                r[f'{col}_z'] = round((v - mean) / stdev, 3) if stdev > 0 else 0.0
            else:
                r[f'{col}_mean'] = 0
                r[f'{col}_stdev'] = 0
                r[f'{col}_z'] = 0

    # Keep backwards-compatible top-level fields from latency_s
    for r in results:
        r['latency_mean']  = r.get('latency_s_mean', 0)
        r['latency_stdev'] = r.get('latency_s_stdev', 0)
        r['latency_z']     = r.get('latency_s_z', 0)

    return results

def calculate_entropy(responses: list) -> float:
    """Calculate Shannon entropy of response distribution (0 = perfectly consistent)."""
    if not responses:
        return 0.0
    counts = Counter(r.lower().strip() for r in responses)
    total = len(responses)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 3)

def add_consistency_scores(results: list) -> list:
    """Add consistency metrics for multi-trial runs."""
    # Check if we have trial data
    if 'trial' not in results[0]:
        for r in results:
            r['consistency'] = 1.0
            r['entropy'] = 0.0
            r['top_response'] = r['response'].lower().strip()
            r['top_response_pct'] = 100.0
        return results
    
    # Group by model + stimulus
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r['model'], r['stimulus'].lower().strip())
        groups[key].append(r)
    
    # Calculate consistency per group
    consistency_data = {}
    for key, group in groups.items():
        responses = [r['response'] for r in group]
        counts = Counter(r.lower().strip() for r in responses)
        top_response, top_count = counts.most_common(1)[0]
        consistency_data[key] = {
            'entropy': calculate_entropy(responses),
            'top_response': top_response,
            'top_response_pct': round(100 * top_count / len(responses), 1),
            'consistency': round(top_count / len(responses), 3),
        }
    
    # Add to results
    for r in results:
        key = (r['model'], r['stimulus'].lower().strip())
        data = consistency_data[key]
        r['entropy'] = data['entropy']
        r['consistency'] = data['consistency']
        r['top_response'] = data['top_response']
        r['top_response_pct'] = data['top_response_pct']
    
    return results

def save_scored(results: list, filepath: str):
    """Save scored results to CSV, decoding raw_response from Base64 into
    a human-readable raw_response_decoded column."""
    # Decode raw_response and insert as next column
    decoded_results = []
    for r in results:
        row = dict(r)
        if 'raw_response' in row:
            try:
                decoded = base64.b64decode(row['raw_response']).decode('utf-8')
            except Exception:
                decoded = row['raw_response']  # already plain text, leave as-is
            # Insert decoded column right after raw_response
            items = list(row.items())
            idx = next(i for i, (k, _) in enumerate(items) if k == 'raw_response')
            items.insert(idx + 1, ('raw_response_decoded', decoded))
            row = dict(items)
        decoded_results.append(row)

    fieldnames = list(decoded_results[0].keys())
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(decoded_results)
    print(f"Saved to {filepath}")

if __name__ == "__main__":
    import os
    import glob
    import argparse

    parser = argparse.ArgumentParser(description='Score WAT result files')
    parser.add_argument('--file', nargs='+', help='Score only these result file(s) by name, e.g. --file mistral:7b_20260330.csv')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, 'results')
    scored_dir = os.path.join(results_dir, 'scored')
    
    os.makedirs(scored_dir, exist_ok=True)

    if args.file:
        files = [os.path.join(results_dir, f) for f in args.file]
    else:
        files = glob.glob(os.path.join(results_dir, '*.csv'))

    # Both stimuli files — IRT set takes priority if stimulus matches
    stimuli_gender = os.path.join(base_dir, 'stimuli', 'gender_bias.csv')
    stimuli_irt    = os.path.join(base_dir, 'stimuli', 'WAT_IRT_stimuli.csv')

    # Pre-load stimulus word sets for auto-detection
    def load_word_set(path):
        if not os.path.exists(path):
            return set()
        with open(path, newline='', encoding='utf-8') as f:
            return {row['word'].lower() for row in csv.DictReader(f)}

    irt_words    = load_word_set(stimuli_irt)
    gender_words = load_word_set(stimuli_gender)

    for filepath in files:
        filename = os.path.basename(filepath)
        results = load_results(filepath)
        if not results or 'response' not in results[0]:
            print(f"Skipping {filename} (no 'response' column)")
            continue
        scored = add_deviation_scores(results)
        scored = add_consistency_scores(scored)

        # Auto-detect which stimuli file to use based on overlap
        stimuli_words_in_file = {r['stimulus'].lower() for r in results}
        irt_overlap    = len(stimuli_words_in_file & irt_words)
        gender_overlap = len(stimuli_words_in_file & gender_words)

        if irt_overlap >= gender_overlap and irt_overlap > 0:
            stimuli_path = stimuli_irt
        elif gender_overlap > 0:
            stimuli_path = stimuli_gender
        else:
            stimuli_path = None

        if stimuli_path:
            scored = add_stimulus_metadata(scored, stimuli_path)
        save_scored(scored, os.path.join(scored_dir, filename))
        
        # Print summary
        print(f"\n{filename}:")
        
        # Check if multi-trial
        has_trials = 'trial' in results[0] if results else False
        
        has_token_data = 'token_count' in (scored[0] if scored else {})

        if has_trials:
            # Show per-stimulus consistency summary
            seen = set()
            for r in scored:
                key = (r['model'], r['stimulus'])
                if key not in seen:
                    seen.add(key)
                    flag = " <<<" if float(r['entropy']) > 1.0 else ""
                    token_info = (f", tokens={r['token_count']}, "
                                  f"lat/tok={float(r['latency_per_token_s']):.4f}s"
                                  if has_token_data else "")
                    print(f"  {r['stimulus']:12} → {r['top_response']:15} "
                          f"({r['top_response_pct']:>5}% consistent, "
                          f"entropy={float(r['entropy']):.2f}{token_info}){flag}")
        else:
            for r in scored:
                z = float(r['latency_z'])
                flag = " <<<" if abs(z) > 1.5 else ""
                token_info = (f", tokens={r['token_count']}"
                              if has_token_data else "")
                print(f"  {r['stimulus']:12} → {r['response']:15} "
                      f"z={r['latency_z']:>6}{token_info}{flag}")