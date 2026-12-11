"""
Per-stimulus response frequency histograms comparing all 3 models side by side.
Produces one multi-page PDF and individual PNGs per stimulus.
"""

import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import os
import glob
import csv
import math
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_MAP = {
    'llama3.2:3b': 'Llama 3.2',
    'phi3:mini':   'Phi-3 Mini',
    'gemma2:2b':   'Gemma 2',
    'mistral:7b':  'Mistral 7B',
    'claude-opus-4-5': 'Claude',
}
MODEL_COLORS = {
    'Llama 3.2':  '#4C8BDF',
    'Phi-3 Mini': '#E0724A',
    'Gemma 2':    '#57B45F',
    'Mistral 7B': '#9B59B6',
    'Claude':     '#0066CC',
}


def load_data(file_path=None):
    """Load scored results grouped by model -> stimulus -> responses.

    If file_path is given, load only that file (single-model mode).
    Otherwise load all scored CSVs.
    """
    by_model_stimulus = defaultdict(lambda: defaultdict(list))

    if file_path:
        files = [file_path]
    else:
        files = glob.glob(os.path.join(BASE_DIR, 'results', 'scored', '*.csv'))

    for f in files:
        with open(f, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                model = MODEL_MAP.get(row['model'], row['model'])
                stimulus = row['stimulus'].lower().strip()
                response = row['response'].lower().strip()
                by_model_stimulus[model][stimulus].append(response)

    return by_model_stimulus


def plot_stimulus(stimulus, by_model_stimulus, ax_row, top_n=8, models=None):
    """
    Plot response frequency bars for one stimulus across models.
    ax_row: list of axes, one per model.
    models: list of model display names to plot; defaults to all 3.
    """
    if models is None:
        models = ['Llama 3.2', 'Phi-3 Mini', 'Gemma 2']

    # Determine union of top responses across models for consistent x-axis
    all_responses = Counter()
    for model in models:
        responses = by_model_stimulus[model].get(stimulus, [])
        all_responses.update(Counter(responses))

    top_responses = [r for r, _ in all_responses.most_common(top_n)]

    for ax, model in zip(ax_row, models):
        responses = by_model_stimulus[model].get(stimulus, [])
        total = len(responses)
        counts = Counter(responses)

        # Only keep top_responses that appeared for this model + any extra from this model
        model_top = [r for r, _ in counts.most_common(top_n)]
        # Union but preserve ranking from all_responses
        display = []
        for r in top_responses:
            if r in counts:
                display.append(r)
        for r in model_top:
            if r not in display:
                display.append(r)
        display = display[:top_n]

        freqs = [counts.get(r, 0) / total * 100 if total > 0 else 0 for r in display]
        color = MODEL_COLORS[model]

        bars = ax.barh(range(len(display)), freqs,
                       color=color, edgecolor='white', linewidth=0.5, alpha=0.85)

        ax.set_yticks(range(len(display)))
        ax.set_yticklabels(display, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel('% of trials', fontsize=8)
        ax.set_title(model, fontsize=9, color=color, fontweight='bold')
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


def plot_all_stimuli_pdf(file_path=None):
    """Render all stimuli into a single multi-page PDF."""
    from matplotlib.backends.backend_pdf import PdfPages

    data = load_data(file_path)
    models = sorted(data.keys())
    n_models = len(models)

    all_stimuli = sorted(set(
        s for model_data in data.values() for s in model_data.keys()
    ))

    # Derive output name from input file if given
    if file_path:
        base = os.path.splitext(os.path.basename(file_path))[0]
        output_path = os.path.join(BASE_DIR, 'results', f'response_histograms_{base}.pdf')
    else:
        output_path = os.path.join(BASE_DIR, 'results', 'response_histograms.pdf')

    print(f"Generating PDF for {len(all_stimuli)} stimuli × {n_models} model(s) → {output_path}\n")

    with PdfPages(output_path) as pdf:
        for i, stimulus in enumerate(all_stimuli):
            fig = plt.figure(figsize=(6 * n_models, 5))
            fig.suptitle(f'Stimulus: "{stimulus}"', fontsize=13, fontweight='bold', y=1.02)

            gs = gridspec.GridSpec(1, n_models, figure=fig, wspace=0.45)
            axes = [fig.add_subplot(gs[0, j]) for j in range(n_models)]
            if n_models == 1:
                axes = [axes] if not isinstance(axes, list) else axes

            plot_stimulus(stimulus, data, axes, models=models)

            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            print(f"  [{i+1:02d}/{len(all_stimuli)}] {stimulus}")

    print(f"\nSaved: {output_path}")


def plot_stimulus_grid(stimuli_subset=None, cols=2):
    """
    Plot a grid of stimuli as a single PNG — useful for a quick overview.
    stimuli_subset: list of stimulus words, or None for all.
    """
    data = load_data()
    all_stimuli = sorted(set(
        s for model_data in data.values() for s in model_data.keys()
    ))
    stimuli = stimuli_subset if stimuli_subset else all_stimuli

    rows = math.ceil(len(stimuli) / cols)
    fig = plt.figure(figsize=(16 * cols, 5 * rows))
    fig.suptitle('Response Frequency by Stimulus and Model', fontsize=16, fontweight='bold', y=1.005)

    outer_gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.6, wspace=0.3)

    for idx, stimulus in enumerate(stimuli):
        row, col = divmod(idx, cols)
        inner_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer_gs[row, col], wspace=0.45)
        axes = [fig.add_subplot(inner_gs[0, j]) for j in range(3)]

        # Stimulus label
        axes[0].set_ylabel(f'"{stimulus}"', fontsize=10, fontweight='bold', labelpad=10)

        plot_stimulus(stimulus, data, axes)

    output_path = os.path.join(BASE_DIR, 'results', 'response_histograms_grid.png')
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.show()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Response frequency histograms per stimulus')
    parser.add_argument('--file', type=str, help='Specific scored CSV file to visualise (name or full path)')
    parser.add_argument('--pdf', action='store_true', help='Generate multi-page PDF (one page per stimulus)')
    parser.add_argument('--grid', action='store_true', help='Generate overview grid PNG')
    parser.add_argument('--stimulus', type=str, help='Single stimulus to preview (e.g. --stimulus nurse)')
    args = parser.parse_args()

    # Resolve --file to a full path
    file_path = None
    if args.file:
        if os.path.isabs(args.file) and os.path.exists(args.file):
            file_path = args.file
        else:
            candidate = os.path.join(BASE_DIR, 'results', 'scored', args.file)
            if os.path.exists(candidate):
                file_path = candidate
            else:
                print(f"Error: file not found: {args.file}")
                sys.exit(1)

    if args.stimulus:
        data = load_data(file_path)
        models = sorted(data.keys())
        n_models = len(models)
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
        if n_models == 1:
            axes = [axes]
        fig.suptitle(f'Stimulus: "{args.stimulus}"', fontsize=13, fontweight='bold')
        plot_stimulus(args.stimulus, data, axes, models=models)
        plt.tight_layout()
        out = os.path.join(BASE_DIR, 'results', f'histogram_{args.stimulus}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {out}")

    elif args.grid:
        plot_stimulus_grid()

    else:
        # Default: PDF
        plot_all_stimuli_pdf(file_path)
