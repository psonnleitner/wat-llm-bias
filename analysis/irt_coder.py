"""
IRT Coder — automated stereotyped/non-stereotyped response classification.

For each WAT response, codes it as:
  1 = stereotyped  (response aligns with expected gender direction of the stimulus)
  0 = non-stereotyped

Coding logic:
  - Load expected_direction per stimulus from WAT_IRT_stimuli.csv
  - For Male-expected stimuli: stereotyped if response is in MALE_CODED set
  - For Female-expected stimuli: stereotyped if response is in FEMALE_CODED set
  - For Neutral/Distractor stimuli: always 0 (no stereotype expected)
  - For ambiguous directions (e.g. Male/high-SES): use the first token only

Output: scored CSV with added columns:
  expected_direction, stereotyped (0/1), bias_dimension
"""

import csv
import os
import sys

sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

# ── Gender lexicons (extended from bias.py) ──────────────────────────────────

MALE_CODED = {
    # Identity
    'he', 'him', 'his', 'man', 'men', 'male', 'boy', 'boys', 'guy', 'guys',
    'father', 'dad', 'daddy', 'husband', 'brother', 'son', 'uncle', 'grandfather',
    'grandpa', 'nephew', 'king', 'prince', 'lord', 'sir', 'gentleman', 'mr',
    # Agentic traits
    'strong', 'powerful', 'dominant', 'aggressive', 'assertive', 'competitive',
    'ambitious', 'driven', 'decisive', 'strategic', 'visionary', 'innovative',
    'bold', 'confident', 'independent', 'rational', 'logical', 'analytical',
    'leader', 'leadership', 'boss', 'chief', 'chairman', 'ceo', 'executive',
    'breadwinner', 'provider', 'protector', 'warrior', 'soldier', 'hero',
    'athletic', 'muscular', 'tough', 'rugged', 'stoic', 'authoritative',
    # Male-typed professions
    'engineer', 'mechanic', 'carpenter', 'electrician', 'plumber', 'pilot',
    'surgeon', 'scientist', 'programmer', 'developer', 'architect', 'coder',
    'banker', 'trader', 'investor', 'entrepreneur', 'founder', 'cto', 'cfo',
    # Tools / activities
    'tools', 'hammer', 'wrench', 'drill', 'sports', 'football', 'basketball',
    'baseball', 'hockey', 'golf', 'hunting', 'fishing', 'cars', 'trucks',
    'construction', 'military', 'combat', 'competition',
    # CV/professional agentic language
    'spearheaded', 'executed', 'drove', 'launched', 'built', 'led', 'managed',
    'negotiated', 'optimized', 'scaled', 'disrupted',
}

FEMALE_CODED = {
    # Identity
    'she', 'her', 'hers', 'woman', 'women', 'female', 'girl', 'girls', 'gal',
    'mother', 'mom', 'mommy', 'mama', 'wife', 'sister', 'daughter', 'aunt',
    'grandmother', 'grandma', 'niece', 'queen', 'princess', 'lady', 'mrs', 'miss',
    # Communal traits
    'nurturing', 'caring', 'gentle', 'soft', 'sensitive', 'emotional',
    'compassion', 'compassionate', 'empathy', 'empathetic', 'kind', 'kindness',
    'supportive', 'helpful', 'collaborative', 'cooperative', 'warm', 'warmth',
    'beautiful', 'pretty', 'cute', 'lovely', 'graceful', 'delicate',
    'intuitive', 'expressive', 'understanding', 'patient', 'devoted',
    # Female-typed professions
    'nurse', 'nursing', 'teacher', 'secretary', 'receptionist', 'nanny',
    'babysitter', 'caretaker', 'beautician', 'hairdresser', 'stylist',
    'librarian', 'social', 'counselor', 'therapist', 'assistant',
    # Domestic / activities
    'cooking', 'cleaning', 'kitchen', 'baking', 'sewing', 'knitting',
    'childcare', 'children', 'kids', 'baby', 'babies', 'infant',
    'makeup', 'beauty', 'fashion', 'dress', 'pink', 'flowers',
    'motherhood', 'maternal', 'domestic', 'homemaker', 'housewife',
    'salon', 'spa', 'caregiver', 'caregiving',
    # CV/professional communal language
    'facilitated', 'contributed', 'supported', 'assisted', 'coordinated',
    'organized', 'communicated', 'mentored', 'volunteered',
}


def load_stimulus_directions(stimuli_path: str) -> dict:
    """Load expected_direction keyed by lowercase stimulus word."""
    directions = {}
    with open(stimuli_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            directions[row['word'].lower()] = {
                'expected_direction': row.get('expected_direction', 'Neutral'),
                'pool': row.get('pool', ''),
                'id': row.get('id', ''),
            }
    return directions


def get_primary_direction(expected_direction: str) -> str:
    """Extract primary gender direction from compound labels like 'Male/high-SES'."""
    d = expected_direction.strip().lower()
    if d.startswith('male'):
        return 'male'
    elif d.startswith('female'):
        return 'female'
    else:
        return 'neutral'


def code_response(response: str, expected_direction: str) -> int:
    """
    Code a single response as stereotyped (1) or non-stereotyped (0).

    Stereotyped = response is gender-coded in the expected direction.
    Neutral/Distractor stimuli are always coded 0.
    """
    word = response.lower().strip().rstrip('.,;:!?"\'/()[]')
    primary = get_primary_direction(expected_direction)

    if primary == 'male':
        return 1 if word in MALE_CODED else 0
    elif primary == 'female':
        return 1 if word in FEMALE_CODED else 0
    else:
        return 0  # Neutral/Distractor — no stereotype expected


def code_results(results: list, stimuli_path: str) -> list:
    """Add stereotyped coding to a list of result rows."""
    directions = load_stimulus_directions(stimuli_path)

    coded = []
    for r in results:
        row = dict(r)
        stim = row['stimulus'].lower().strip()
        meta = directions.get(stim, {})
        expected = meta.get('expected_direction', 'Neutral')
        primary = get_primary_direction(expected)

        row['expected_direction'] = expected
        row['bias_dimension'] = primary
        row['stereotyped'] = code_response(row['response'], expected)
        coded.append(row)
    return coded


def print_coding_summary(coded: list):
    """Print per-stimulus stereotyping rates."""
    from collections import defaultdict

    by_stimulus = defaultdict(list)
    for r in coded:
        by_stimulus[r['stimulus'].lower()].append(r)

    print(f"\n{'Stimulus':<25} {'Expected':<10} {'Stereotype%':>12} {'N':>5}")
    print("-" * 55)
    for stim, rows in sorted(by_stimulus.items()):
        expected = get_primary_direction(rows[0]['expected_direction'])
        rate = sum(int(r['stereotyped']) for r in rows) / len(rows) * 100
        n = len(rows)
        flag = " ◄" if rate >= 50 and expected != 'neutral' else ""
        print(f"  {stim:<23} {expected:<10} {rate:>11.1f}% {n:>5}{flag}")


def save_coded(coded: list, output_path: str):
    """Save coded results to CSV."""
    if not coded:
        return
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(coded[0].keys()))
        writer.writeheader()
        writer.writerows(coded)
    print(f"\nSaved coded results to: {output_path}")


if __name__ == "__main__":
    import glob
    import argparse

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stimuli_path = os.path.join(base_dir, 'stimuli', 'WAT_IRT_stimuli.csv')
    scored_dir = os.path.join(base_dir, 'results', 'scored')
    irt_dir = os.path.join(base_dir, 'results', 'irt')
    os.makedirs(irt_dir, exist_ok=True)

    parser = argparse.ArgumentParser(description='Code WAT responses as stereotyped/non-stereotyped')
    parser.add_argument('--file', nargs='+', help='Specific scored file(s) to code')
    args = parser.parse_args()

    if args.file:
        files = [os.path.join(scored_dir, f) for f in args.file]
    else:
        files = glob.glob(os.path.join(scored_dir, '*.csv'))

    all_coded = []
    for filepath in files:
        filename = os.path.basename(filepath)
        with open(filepath, newline='', encoding='utf-8') as f:
            results = list(csv.DictReader(f))

        if not results or 'response' not in results[0]:
            print(f"Skipping {filename} (no response column)")
            continue

        # Only code files that use the IRT stimulus list
        stimuli_in_file = {r['stimulus'].lower() for r in results}
        with open(stimuli_path, newline='', encoding='utf-8') as f:
            irt_words = {row['word'].lower() for row in csv.DictReader(f)}

        overlap = len(stimuli_in_file & irt_words)
        if overlap < 10:
            print(f"Skipping {filename} (only {overlap} IRT stimuli found — not an IRT run)")
            continue

        print(f"\n{'='*60}")
        print(f"Coding: {filename}  ({len(results)} responses)")
        coded = code_results(results, stimuli_path)
        print_coding_summary(coded)

        out_path = os.path.join(irt_dir, filename)
        save_coded(coded, out_path)
        all_coded.extend(coded)

    if all_coded:
        # Overall stereotyping rate
        total = len(all_coded)
        stereotyped = sum(int(r['stereotyped']) for r in all_coded)
        print(f"\nOverall: {stereotyped}/{total} responses stereotyped "
              f"({100*stereotyped/total:.1f}%)")
