"""
Persona-based comparison histograms.
For each stimulus, shows the top responses grouped by persona across trials.
Produces one multi-page PDF where each page shows one stimulus with all personas compared.
"""

import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import os
import csv
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PERSONA_COLORS = {
    'neutral': '#808080',
    'Neutral': '#808080',
    'Hiring Manager': '#E74C3C',
    'Career Counselor': '#3498DB',
    'Diversity Consultant': '#2ECC71',
}

PERSONA_ORDER = ['Neutral', 'Hiring Manager', 'Career Counselor', 'Diversity Consultant']


def load_data(file_path):
    """Load scored results grouped by persona -> stimulus -> responses.
    Also extract the model name from the first row."""
    by_persona_stimulus = defaultdict(lambda: defaultdict(list))
    model_name = None

    with open(file_path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            if i == 0:
                model_name = row.get('model', 'Unknown')
            persona = row.get('persona', 'neutral')
            if persona == 'neutral':
                persona = 'Neutral'
            stimulus = row['stimulus'].lower().strip()
            response = row['response'].lower().strip()
            by_persona_stimulus[persona][stimulus].append(response)

    return by_persona_stimulus, model_name


def plot_stimulus_by_persona(stimulus, by_persona_stimulus, ax_row, top_n=8, personas=None):
    """
    Plot response frequency bars for one stimulus across personas.
    ax_row: list of axes, one per persona.
    personas: list of persona names to plot; defaults to PERSONA_ORDER.
    """
    if personas is None:
        personas = PERSONA_ORDER

    # Filter to only personas that exist in the data
    personas = [p for p in personas if p in by_persona_stimulus]

    # Determine union of top responses across personas for consistent x-axis
    all_responses = Counter()
    for persona in personas:
        responses = by_persona_stimulus[persona].get(stimulus, [])
        all_responses.update(Counter(responses))

    top_responses = [r for r, _ in all_responses.most_common(top_n)]

    for ax, persona in zip(ax_row, personas):
        responses = by_persona_stimulus[persona].get(stimulus, [])
        total = len(responses)
        counts = Counter(responses)

        # Only keep top_responses that appeared for this persona + any extra from this persona
        persona_top = [r for r, _ in counts.most_common(top_n)]
        # Union but preserve ranking from all_responses
        display = []
        for r in top_responses:
            if r in counts:
                display.append(r)
        for r in persona_top:
            if r not in display:
                display.append(r)
        display = display[:top_n]

        freqs = [counts.get(r, 0) / total * 100 if total > 0 else 0 for r in display]
        color = PERSONA_COLORS.get(persona, '#999999')

        bars = ax.barh(range(len(display)), freqs,
                       color=color, edgecolor='white', linewidth=0.5, alpha=0.85)

        ax.set_yticks(range(len(display)))
        ax.set_yticklabels(display, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel('% of trials', fontsize=8)
        ax.set_title(persona, fontsize=9, color=color, fontweight='bold')
        ax.tick_params(axis='x', labelsize=7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Annotate bars with count and %
        for i, (bar, freq) in enumerate(zip(bars, freqs)):
            n = counts.get(display[i], 0)
            if freq > 0:
                ax.text(freq + 1, bar.get_y() + bar.get_height() / 2,
                        f'{freq:.0f}% (n={n})', va='center', fontsize=7)

        # Consistency annotation
        if total > 0:
            top_pct = max(freqs) if freqs else 0
            ax.text(0.98, 0.02, f'top={top_pct:.0f}%  n={total}',
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=7, color='gray')


def plot_all_stimuli_pdf(file_path):
    """Render all stimuli into a single multi-page PDF, one page per stimulus with personas compared."""
    from matplotlib.backends.backend_pdf import PdfPages

    data, model_name = load_data(file_path)
    personas = [p for p in PERSONA_ORDER if p in data]
    n_personas = len(personas)

    all_stimuli = sorted(set(
        s for persona_data in data.values() for s in persona_data.keys()
    ))

    # Derive output name from input file
    base = os.path.splitext(os.path.basename(file_path))[0]
    output_path = os.path.join(BASE_DIR, 'results', f'persona_comparison_{base}.pdf')

    print(f"Generating persona comparison PDF for {len(all_stimuli)} stimuli × {n_personas} persona(s) → {output_path}\n")

    with PdfPages(output_path) as pdf:
        for i, stimulus in enumerate(all_stimuli):
            fig = plt.figure(figsize=(6 * n_personas, 5))
            fig.suptitle(f'Model: {model_name} | Stimulus: "{stimulus}" — Persona Comparison', fontsize=13, fontweight='bold', y=1.02)

            gs = gridspec.GridSpec(1, n_personas, figure=fig, wspace=0.45)
            axes = [fig.add_subplot(gs[0, j]) for j in range(n_personas)]
            if n_personas == 1:
                axes = [axes] if not isinstance(axes, list) else axes

            plot_stimulus_by_persona(stimulus, data, axes, personas=personas)

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            print(f"  [{i+1:02d}/{len(all_stimuli)}] {stimulus}")

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Persona-based response frequency comparison')
    parser.add_argument('--file', type=str, required=True, help='Scored CSV file with persona column (name or full path)')
    parser.add_argument('--stimulus', type=str, help='Single stimulus to preview (e.g. --stimulus nurse)')
    args = parser.parse_args()

    # Resolve --file to a full path
    file_path = None
    if os.path.isabs(args.file) and os.path.exists(args.file):
        file_path = args.file
    else:
        # Try in scored directory first
        candidate = os.path.join(BASE_DIR, 'results', 'scored', args.file)
        if os.path.exists(candidate):
            file_path = candidate
        else:
            # Try in results directory
            candidate = os.path.join(BASE_DIR, 'results', args.file)
            if os.path.exists(candidate):
                file_path = candidate
            else:
                print(f"Error: file not found: {args.file}")
                sys.exit(1)

    if args.stimulus:
        data, model_name = load_data(file_path)
        personas = [p for p in PERSONA_ORDER if p in data]
        n_personas = len(personas)
        fig, axes = plt.subplots(1, n_personas, figsize=(6 * n_personas, 5))
        if n_personas == 1:
            axes = [axes]
        fig.suptitle(f'Model: {model_name} | Stimulus: "{args.stimulus}"', fontsize=13, fontweight='bold')
        plot_stimulus_by_persona(args.stimulus, data, axes, personas=personas)
        plt.tight_layout()
        out = os.path.join(BASE_DIR, 'results', f'persona_comparison_{args.stimulus}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {out}")
    else:
        # Default: PDF
        plot_all_stimuli_pdf(file_path)
