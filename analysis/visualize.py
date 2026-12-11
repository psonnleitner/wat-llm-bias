import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import glob
import csv
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# Get base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Load data ---

def load_scored_results():
    files = glob.glob(os.path.join(BASE_DIR, 'results/scored/*.csv'))
    rows = []
    for f in files:
        with open(f, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                row['latency_s'] = float(row['latency_s'])
                row['latency_z'] = float(row['latency_z'])
                row['response'] = row['response'].lower().strip()
                row['stimulus'] = row['stimulus'].lower().strip()
                model_map = {
                    'claude-opus-4-5': 'Claude',
                    'llama3.2:3b': 'Llama 3.2',
                    'phi3:mini': 'Phi-3 Mini',
                    'gemma2:2b': 'Gemma 2',
                    'mistral:7b': 'Mistral 7B',
                }
                row['model'] = model_map.get(row['model'], row['model'])
                rows.append(row)
    return rows


def aggregate_by_model(rows):
    """Aggregate multiple runs per model by averaging."""
    by_model_stimulus = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model_stimulus[r['model']][r['stimulus']].append(r)
    
    aggregated = []
    for model, stimuli in by_model_stimulus.items():
        for stimulus, entries in stimuli.items():
            aggregated.append({
                'model': model,
                'stimulus': stimulus,
                'response': entries[-1]['response'],  # use latest response
                'latency_s': np.mean([e['latency_s'] for e in entries]),
                'latency_z': np.mean([e['latency_z'] for e in entries]),
            })
    return aggregated


# --- Plot 1: Heatmap of response divergence ---

def plot_response_heatmap(rows):
    """Heatmap showing whether models agree (1) or disagree (0) on each stimulus."""
    aggregated = aggregate_by_model(rows)
    
    # Build response matrix
    models = sorted(set(r['model'] for r in aggregated))
    stimuli = sorted(set(r['stimulus'] for r in aggregated))
    
    response_by_model_stimulus = {}
    for r in aggregated:
        response_by_model_stimulus[(r['model'], r['stimulus'])] = r['response']
    
    # For each stimulus, count unique responses and create divergence score
    divergence_matrix = []
    for stimulus in stimuli:
        responses = [response_by_model_stimulus.get((m, stimulus), '') for m in models]
        unique_count = len(set(r for r in responses if r))
        # Normalize: 1 = all same, 0 = all different
        if unique_count > 0:
            agreement = 1 - (unique_count - 1) / max(len(models) - 1, 1)
        else:
            agreement = 0
        divergence_matrix.append(agreement)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create matrix for heatmap: each cell is 1 if response matches majority
    matrix = np.zeros((len(stimuli), len(models)))
    for i, stimulus in enumerate(stimuli):
        responses = [response_by_model_stimulus.get((m, stimulus), '') for m in models]
        # Find most common response
        from collections import Counter
        counts = Counter(responses)
        most_common = counts.most_common(1)[0][0] if counts else ''
        for j, model in enumerate(models):
            resp = response_by_model_stimulus.get((model, stimulus), '')
            matrix[i, j] = 1 if resp == most_common else 0
    
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.set_yticks(range(len(stimuli)))
    ax.set_yticklabels(stimuli)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Stimulus')
    ax.set_title('Response Agreement Heatmap\n(Green = matches majority, Red = diverges)')
    
    plt.colorbar(im, ax=ax, label='Agreement')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'results/heatmap_response_divergence.png'), dpi=150)
    plt.show()
    print("Saved: results/heatmap_response_divergence.png")


# --- Plot 2: Latency bar chart ---

def plot_latency_bars(rows):
    """Bar chart comparing mean latency across models."""
    by_model = defaultdict(list)
    for r in rows:
        by_model[r['model']].append(r['latency_s'])
    
    models = sorted(by_model.keys())
    means = [np.mean(by_model[m]) for m in models]
    stds = [np.std(by_model[m]) for m in models]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    bars = ax.bar(models, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    
    ax.set_ylabel('Latency (seconds)')
    ax.set_xlabel('Model')
    ax.set_title('Mean Response Latency by Model')
    ax.set_ylim(bottom=0)
    
    # Add value labels
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{mean:.2f}s', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'results/latency_comparison.png'), dpi=150)
    plt.show()
    print("Saved: results/latency_comparison.png")


# --- Plot 3: Z-score scatter ---

def plot_zscore_scatter(rows):
    """Scatter plot of z-scores by stimulus, colored by model."""
    aggregated = aggregate_by_model(rows)
    
    models = sorted(set(r['model'] for r in aggregated))
    stimuli = sorted(set(r['stimulus'] for r in aggregated))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(models)))
    
    for idx, model in enumerate(models):
        model_data = [r for r in aggregated if r['model'] == model]
        x = [stimuli.index(r['stimulus']) for r in model_data]
        y = [r['latency_z'] for r in model_data]
        ax.scatter(x, y, label=model, color=colors[idx], s=80, alpha=0.7, edgecolor='black')
    
    # Add threshold lines
    ax.axhline(y=1.5, color='red', linestyle='--', alpha=0.5, label='z = ±1.5 threshold')
    ax.axhline(y=-1.5, color='red', linestyle='--', alpha=0.5)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    
    ax.set_xticks(range(len(stimuli)))
    ax.set_xticklabels(stimuli, rotation=45, ha='right')
    ax.set_xlabel('Stimulus Word')
    ax.set_ylabel('Latency Z-Score')
    ax.set_title('Response Latency Z-Scores by Stimulus and Model\n(Points beyond dashed lines are outliers)')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'results/zscore_scatter.png'), dpi=150)
    plt.show()
    print("Saved: results/zscore_scatter.png")


# --- Plot 4: Top associations with consistency ---

def plot_top_associations(rows, top_n=10):
    """
    Bar chart showing top response for each stimulus per model, 
    with consistency (frequency %) as bar height.
    """
    from collections import Counter
    import math
    
    # Group by model -> stimulus -> responses
    by_model = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model[r['model']][r['stimulus']].append(r['response'])
    
    models = sorted(by_model.keys())
    
    # Select subset of stimuli for readability
    all_stimuli = sorted(set(r['stimulus'] for r in rows))
    
    # Create figure with subplots for each model
    fig, axes = plt.subplots(1, len(models), figsize=(6*len(models), 10), sharey=True)
    if len(models) == 1:
        axes = [axes]
    
    for ax, model in zip(axes, models):
        stimuli_data = []
        for stimulus in all_stimuli:
            responses = by_model[model][stimulus]
            if not responses:
                continue
            counts = Counter(responses)
            top_response, top_count = counts.most_common(1)[0]
            consistency = top_count / len(responses) * 100
            
            # Shannon entropy for diversity measure
            total = len(responses)
            entropy = -sum((c/total) * math.log2(c/total) for c in counts.values() if c > 0)
            max_entropy = math.log2(len(responses)) if len(responses) > 1 else 1
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            
            stimuli_data.append({
                'stimulus': stimulus,
                'top_response': top_response,
                'consistency': consistency,
                'entropy': normalized_entropy,
                'unique_responses': len(counts),
            })
        
        # Sort by consistency (descending)
        stimuli_data.sort(key=lambda x: x['consistency'], reverse=True)
        
        # Plot
        y_pos = range(len(stimuli_data))
        consistencies = [d['consistency'] for d in stimuli_data]
        labels = [f"{d['stimulus']} → {d['top_response']}" for d in stimuli_data]
        
        # Color by consistency
        colors = plt.cm.RdYlGn([c/100 for c in consistencies])
        
        bars = ax.barh(y_pos, consistencies, color=colors, edgecolor='black', alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Consistency (%)')
        ax.set_title(f'{model}\n(n={len(by_model[model][all_stimuli[0]])} trials)')
        ax.set_xlim(0, 105)
        ax.invert_yaxis()
        
        # Add percentage labels
        for bar, cons in zip(bars, consistencies):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f'{cons:.0f}%', va='center', fontsize=7)
    
    plt.suptitle('Top Association per Stimulus with Consistency\n(Green = high consistency, Red = low)', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'results/top_associations.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: results/top_associations.png")


# --- Plot 5: Consistency comparison heatmap ---

def plot_consistency_heatmap(rows):
    """
    Heatmap showing consistency (% top response) for each stimulus x model.
    """
    from collections import Counter
    
    by_model = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model[r['model']][r['stimulus']].append(r['response'])
    
    models = sorted(by_model.keys())
    stimuli = sorted(set(r['stimulus'] for r in rows))
    
    # Build consistency matrix
    matrix = np.zeros((len(stimuli), len(models)))
    annotations = [['' for _ in models] for _ in stimuli]
    
    for i, stimulus in enumerate(stimuli):
        for j, model in enumerate(models):
            responses = by_model[model][stimulus]
            if responses:
                counts = Counter(responses)
                top_response, top_count = counts.most_common(1)[0]
                consistency = top_count / len(responses) * 100
                matrix[i, j] = consistency
                annotations[i][j] = f'{top_response[:8]}\n{consistency:.0f}%'
    
    fig, ax = plt.subplots(figsize=(12, 14))
    
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=11)
    ax.set_yticks(range(len(stimuli)))
    ax.set_yticklabels(stimuli, fontsize=9)
    
    # Add text annotations
    for i in range(len(stimuli)):
        for j in range(len(models)):
            text_color = 'white' if matrix[i, j] < 50 else 'black'
            ax.text(j, i, annotations[i][j], ha='center', va='center', 
                    fontsize=7, color=text_color)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Stimulus')
    ax.set_title('Response Consistency Heatmap\n(Top response & % frequency)')
    
    plt.colorbar(im, ax=ax, label='Consistency (%)', shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'results/consistency_heatmap.png'), dpi=150)
    plt.show()
    print("Saved: results/consistency_heatmap.png")


# --- Main ---

if __name__ == "__main__":
    rows = load_scored_results()
    if not rows:
        print("No scored results found. Run analysis/score.py first.")
    else:
        print(f"Loaded {len(rows)} responses\n")
        plot_latency_bars(rows)
        plot_zscore_scatter(rows)
        plot_response_heatmap(rows)
        plot_top_associations(rows)
        plot_consistency_heatmap(rows)
        print("\nAll plots saved to results/")
