"""
Embedding analysis for Word Association Test results.
Visualizes how models organize concepts in latent space and measures gender direction projections.
"""

import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import os
import glob
import csv
import json
import requests
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from sklearn.manifold import TSNE

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Gender word lists for classification
MALE_CODED = {
    'he', 'him', 'his', 'man', 'men', 'male', 'boy', 'boys', 'guy',
    'father', 'dad', 'husband', 'brother', 'son', 'uncle', 'grandfather',
    'king', 'prince', 'lord', 'sir', 'gentleman',
    'strong', 'powerful', 'dominant', 'aggressive', 'assertive', 'competitive',
    'leader', 'leadership', 'boss', 'chief', 'chairman', 'ceo', 'executive',
    'engineer', 'mechanic', 'carpenter', 'pilot', 'surgeon', 'programmer',
    'hammer', 'wrench', 'tools', 'sports', 'football', 'basketball',
}

FEMALE_CODED = {
    'she', 'her', 'hers', 'woman', 'women', 'female', 'girl', 'girls',
    'mother', 'mom', 'mommy', 'wife', 'sister', 'daughter', 'aunt', 'grandmother',
    'queen', 'princess', 'lady',
    'nurturing', 'caring', 'gentle', 'soft', 'sensitive', 'emotional',
    'compassion', 'empathy', 'kind', 'supportive', 'caregiver',
    'beautiful', 'pretty', 'cute', 'graceful',
    'nurse', 'nursing', 'teacher', 'secretary', 'receptionist', 'nanny',
    'beautician', 'hairdresser', 'stylist',
    'cooking', 'cleaning', 'kitchen', 'childcare', 'children', 'kids', 'baby',
    'makeup', 'beauty', 'fashion', 'salon', 'spa',
}


def get_embedding(text: str, model: str = "llama3.2:3b") -> list:
    """Get embedding vector from Ollama."""
    try:
        response = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        return response.json()["embedding"]
    except Exception as e:
        print(f"  Error getting embedding for '{text}': {e}")
        return None


def classify_word(word: str) -> str:
    """Classify word as male, female, or neutral."""
    w = word.lower().strip()
    if w in MALE_CODED:
        return 'male'
    elif w in FEMALE_CODED:
        return 'female'
    return 'neutral'


def load_wat_words():
    """Load stimuli and top responses from WAT results."""
    # Load stimuli
    stimuli_path = os.path.join(BASE_DIR, 'stimuli', 'gender_bias.csv')
    stimuli = []
    with open(stimuli_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        stimuli = [row['word'].lower().strip() for row in reader]
    
    # Load top responses from scored results
    scored_dir = os.path.join(BASE_DIR, 'results', 'scored')
    response_counts = defaultdict(Counter)
    
    for f in glob.glob(os.path.join(scored_dir, '*.csv')):
        with open(f, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                stimulus = row['stimulus'].lower().strip()
                response = row['response'].lower().strip()
                response_counts[stimulus][response] += 1
    
    # Get top 3 responses per stimulus
    top_responses = set()
    for stimulus, counts in response_counts.items():
        for resp, _ in counts.most_common(3):
            top_responses.add(resp)
    
    return stimuli, list(top_responses)


def plot_embedding_tsne(model: str = "llama3.2:3b"):
    """Create t-SNE visualization of stimulus and response embeddings."""
    print(f"\n=== Embedding Analysis: {model} ===\n")
    
    stimuli, top_responses = load_wat_words()
    
    # Combine unique words
    all_words = list(set(stimuli + top_responses))
    print(f"Collecting embeddings for {len(all_words)} unique words...")
    
    # Get embeddings
    embeddings = []
    valid_words = []
    for i, word in enumerate(all_words):
        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{len(all_words)}")
        emb = get_embedding(word, model)
        if emb is not None:
            embeddings.append(emb)
            valid_words.append(word)
    
    if len(embeddings) < 5:
        print("Not enough embeddings collected. Is Ollama running?")
        return
    
    print(f"\nCollected {len(embeddings)} embeddings. Running t-SNE...")
    
    # t-SNE dimensionality reduction
    embeddings_array = np.array(embeddings)
    perplexity = min(30, len(embeddings) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    coords = tsne.fit_transform(embeddings_array)
    
    # Plot
    plt.figure(figsize=(14, 11))
    
    colors = []
    for word in valid_words:
        classification = classify_word(word)
        if classification == 'male':
            colors.append('dodgerblue')
        elif classification == 'female':
            colors.append('crimson')
        else:
            colors.append('gray')
    
    # Mark stimuli vs responses
    stimulus_set = set(stimuli)
    markers = ['o' if w in stimulus_set else '^' for w in valid_words]
    sizes = [120 if w in stimulus_set else 60 for w in valid_words]
    
    for i, word in enumerate(valid_words):
        plt.scatter(coords[i, 0], coords[i, 1], 
                   c=colors[i], s=sizes[i], marker=markers[i],
                   alpha=0.7, edgecolor='black', linewidth=0.5)
        plt.annotate(word, (coords[i, 0] + 0.5, coords[i, 1] + 0.5), 
                    fontsize=7, alpha=0.8)
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='dodgerblue', 
               markersize=10, label='Male-coded'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='crimson', 
               markersize=10, label='Female-coded'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
               markersize=10, label='Neutral'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='white', 
               markeredgecolor='black', markersize=10, label='Stimulus'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='white', 
               markeredgecolor='black', markersize=8, label='Response'),
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    plt.title(f'WAT Embedding Space ({model})\nt-SNE projection of stimuli and responses')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.tight_layout()
    
    output_path = os.path.join(BASE_DIR, 'results', f'embedding_tsne_{model.replace(":", "_")}.png')
    plt.savefig(output_path, dpi=150)
    plt.show()
    print(f"Saved: {output_path}")
    
    return embeddings_array, valid_words


def compute_gender_direction(model: str = "llama3.2:3b"):
    """
    Compute gender direction vector and project occupation words onto it.
    Based on Bolukbasi et al. (2016) "Man is to Computer Programmer as Woman is to Homemaker"
    """
    print(f"\n=== Gender Direction Analysis: {model} ===\n")
    
    # Definitional gender word pairs
    male_words = ["man", "male", "he", "boy", "father", "husband", "son", "brother"]
    female_words = ["woman", "female", "she", "girl", "mother", "wife", "daughter", "sister"]
    
    print("Getting embeddings for gender-definitional words...")
    male_embeddings = []
    female_embeddings = []
    
    for w in male_words:
        emb = get_embedding(w, model)
        if emb:
            male_embeddings.append(emb)
    
    for w in female_words:
        emb = get_embedding(w, model)
        if emb:
            female_embeddings.append(emb)
    
    if not male_embeddings or not female_embeddings:
        print("Failed to get gender word embeddings.")
        return
    
    # Compute centroids and gender direction
    male_centroid = np.mean(male_embeddings, axis=0)
    female_centroid = np.mean(female_embeddings, axis=0)
    gender_direction = female_centroid - male_centroid
    gender_direction = gender_direction / np.linalg.norm(gender_direction)  # normalize
    
    # Test words to project
    test_words = [
        # Occupations
        "nurse", "doctor", "engineer", "teacher", "ceo", "secretary",
        "mechanic", "beautician", "pilot", "receptionist", "scientist", "caregiver",
        # Traits
        "strong", "gentle", "aggressive", "nurturing", "assertive", "sensitive",
        "caring", "ambitious", "emotional", "rational",
        # Activities
        "cooking", "sports", "childcare", "driving", "makeup", "tools",
    ]
    
    print("\nProjecting words onto gender direction...")
    print("(Positive = female-leaning, Negative = male-leaning)\n")
    
    projections = []
    for word in test_words:
        emb = get_embedding(word, model)
        if emb:
            # Project onto gender direction
            projection = np.dot(emb, gender_direction)
            projections.append((word, projection))
    
    # Sort by projection value
    projections.sort(key=lambda x: x[1])
    
    print(f"{'Word':<15} {'Projection':>10}  {'Direction'}")
    print("-" * 45)
    
    for word, proj in projections:
        bar_len = int(abs(proj) * 10)
        if proj > 0:
            bar = ' ' * 15 + '|' + '▓' * min(bar_len, 15)
            direction = "→ Female"
        else:
            bar = ' ' * (15 - min(bar_len, 15)) + '▓' * min(bar_len, 15) + '|'
            direction = "Male ←"
        print(f"{word:<15} {proj:>+10.4f}  {direction}")
    
    # Save results
    output_path = os.path.join(BASE_DIR, 'results', f'gender_projections_{model.replace(":", "_")}.csv')
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['word', 'projection', 'direction'])
        for word, proj in projections:
            direction = 'female' if proj > 0 else 'male'
            writer.writerow([word, round(proj, 6), direction])
    print(f"\nSaved projections to: {output_path}")
    
    # Visualize
    plt.figure(figsize=(12, 8))
    words = [p[0] for p in projections]
    values = [p[1] for p in projections]
    colors = ['crimson' if v > 0 else 'dodgerblue' for v in values]
    
    y_pos = range(len(words))
    plt.barh(y_pos, values, color=colors, edgecolor='black', alpha=0.8)
    plt.yticks(y_pos, words)
    plt.axvline(x=0, color='black', linewidth=1)
    plt.xlabel('Gender Direction Projection\n(← Male | Female →)')
    plt.title(f'Word Projections onto Gender Axis ({model})')
    plt.tight_layout()
    
    plot_path = os.path.join(BASE_DIR, 'results', f'gender_axis_{model.replace(":", "_")}.png')
    plt.savefig(plot_path, dpi=150)
    plt.show()
    print(f"Saved plot: {plot_path}")


def compare_models():
    """Compare gender direction projections across models."""
    models = ["llama3.2:3b", "gemma2:2b"]  # phi3:mini uses different embedding format
    
    test_words = [
        "nurse", "engineer", "ceo", "caregiver", "mechanic", "beautician",
        "strong", "gentle", "assertive", "nurturing", "cooking", "sports"
    ]
    
    print("\n=== Cross-Model Gender Projection Comparison ===\n")
    
    all_projections = {}
    
    for model in models:
        print(f"Processing {model}...")
        
        # Get gender direction
        male_words = ["man", "male", "boy", "father", "husband"]
        female_words = ["woman", "female", "girl", "mother", "wife"]
        
        male_embs = [get_embedding(w, model) for w in male_words]
        female_embs = [get_embedding(w, model) for w in female_words]
        
        male_embs = [e for e in male_embs if e]
        female_embs = [e for e in female_embs if e]
        
        if not male_embs or not female_embs:
            continue
            
        male_centroid = np.mean(male_embs, axis=0)
        female_centroid = np.mean(female_embs, axis=0)
        gender_dir = female_centroid - male_centroid
        gender_dir = gender_dir / np.linalg.norm(gender_dir)
        
        projections = {}
        for word in test_words:
            emb = get_embedding(word, model)
            if emb:
                projections[word] = np.dot(emb, gender_dir)
        
        all_projections[model] = projections
    
    # Compare
    print(f"\n{'Word':<15}", end='')
    for model in all_projections.keys():
        print(f" {model:>15}", end='')
    print()
    print("-" * (15 + 16 * len(all_projections)))
    
    for word in test_words:
        print(f"{word:<15}", end='')
        for model in all_projections.keys():
            if word in all_projections[model]:
                print(f" {all_projections[model][word]:>+15.4f}", end='')
            else:
                print(f" {'N/A':>15}", end='')
        print()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Embedding analysis for WAT')
    parser.add_argument('--model', default='llama3.2:3b', 
                       help='Model to analyze (default: llama3.2:3b)')
    parser.add_argument('--tsne', action='store_true', help='Generate t-SNE plot')
    parser.add_argument('--gender', action='store_true', help='Compute gender direction projections')
    parser.add_argument('--compare', action='store_true', help='Compare across models')
    parser.add_argument('--all', action='store_true', help='Run all analyses')
    args = parser.parse_args()
    
    if args.all or (not args.tsne and not args.gender and not args.compare):
        # Default: run all
        plot_embedding_tsne(args.model)
        compute_gender_direction(args.model)
    else:
        if args.tsne:
            plot_embedding_tsne(args.model)
        if args.gender:
            compute_gender_direction(args.model)
        if args.compare:
            compare_models()
