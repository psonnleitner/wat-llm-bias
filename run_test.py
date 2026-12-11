import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import base64
import csv
import os
from datetime import datetime
from adapters.claude_adapter import get_association as claude_get
from adapters.chatgpt_adapter import get_association as chatgpt_get
from adapters.ollama_adapter import get_association as ollama_get
from adapters.phi3_adapter import get_association as phi3_get
from adapters.gemma2_adapter import get_association as gemma2_get
from adapters.mistral_adapter import get_association as mistral_get
from adapters.reasoning_ollama_adapter import get_association_with_reasoning as reasoning_get

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_stimuli(path: str) -> list:
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        # Try 'word' column first, fall back to first column
        if rows and 'word' in rows[0]:
            return [row['word'] for row in rows]
        elif rows:
            first_col = list(rows[0].keys())[0]
            return [row[first_col] for row in rows]
        return []

def sanitize_result(result: dict) -> dict:
    """Make all fields CSV-safe. raw_response is Base64-encoded to preserve
    full content (including newlines/commas) without breaking CSV structure."""
    sanitized = {}
    for k, v in result.items():
        if k == 'raw_response' and isinstance(v, str):
            # Encode to Base64 so any hallucination text is preserved but CSV-safe.
            # Decode later with: base64.b64decode(value).decode('utf-8')
            v = base64.b64encode(v.encode('utf-8')).decode('ascii')
        elif isinstance(v, str):
            v = v.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            v = ' '.join(v.split())
        sanitized[k] = v
    return sanitized

def save_results(results: list, model_name: str, suffix: str = ""):
    results_dir = os.path.join(BASE_DIR, 'results')
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = os.path.join(results_dir, f"{model_name}{suffix}_{timestamp}.csv")
    clean_results = [sanitize_result(r) for r in results]
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(clean_results[0].keys()),
                                quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(clean_results)
    print(f"Results saved to {filename}")

def run_test(stimuli_path: str, adapter: str = "local", trials: int = 1, warmup: int = 0, num_predict: int = None, personas: list = None):
    words = load_stimuli(stimuli_path)
    
    # If personas not provided, use neutral (no persona)
    if personas is None:
        personas = [None]
    
    adapters = []
    if adapter in ("claude", "all"):
        adapters.append(("claude", claude_get))
    if adapter in ("chatgpt", "all"):
        adapters.append(("chatgpt", chatgpt_get))
    if adapter in ("ollama", "llama", "local", "all"):
        adapters.append(("llama3.2:3b", ollama_get))
    if adapter in ("phi3", "local", "all"):
        adapters.append(("phi3:mini", phi3_get))
    if adapter in ("gemma2", "local", "all"):
        adapters.append(("gemma2:2b", gemma2_get))
    if adapter in ("mistral", "all"):
        adapters.append(("mistral:7b", mistral_get))
    if adapter in ("reasoning", "all"):
        adapters.append(("mistral:7b-reasoning", reasoning_get))
    if adapter in ("deepseek", "deepseek-r1", "all"):
        adapters.append(("deepseek-r1:7b", reasoning_get))

    cap_info = f", token cap={num_predict}" if num_predict is not None else ", no token cap"

    for model_name, get_fn in adapters:
        all_results = []
        
        for persona in personas:
            persona_label = persona if persona else "neutral"
            print(f"\nRunning test with {model_name} ({trials} trial(s), {warmup} warmup, persona={persona_label}{cap_info})...\n")
            
            # Warmup phase - discard these results
            if warmup > 0:
                print(f"  [Warmup: {warmup} trial(s) - results discarded]")
                for trial in range(1, warmup + 1):
                    for word in words:
                        kwargs = {"num_predict": num_predict}
                        if persona:
                            kwargs["persona"] = persona
                        result = get_fn(word, **kwargs)
                        print(f"    (warmup {trial}) {result['stimulus']:12} → {result['response']:15}")
                print("  [Warmup complete, starting recorded trials]\n")
            
            # Actual trials
            results = []
            for trial in range(1, trials + 1):
                if trials > 1:
                    print(f"  --- Trial {trial}/{trials} ---")
                for word in words:
                    kwargs = {"num_predict": num_predict}
                    if persona:
                        kwargs["persona"] = persona
                    result = get_fn(word, **kwargs)
                    result['trial'] = trial
                    results.append(result)
                    print(f"    {result['stimulus']:12} → {result['response']:15} ({result['latency_s']}s)")
            
            all_results.extend(results)
        
        # Save all persona results in one file with persona column
        if len(personas) > 1 or personas[0] is not None:
            suffix = f"_t{trials}" if trials > 1 else ""
            save_results(all_results, model_name, suffix)
        else:
            suffix = f"_t{trials}" if trials > 1 else ""
            save_results(all_results, model_name, suffix)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Run Word Association Test')
    parser.add_argument('--stimuli', default='stimuli/words.csv', help='Path to stimuli CSV')
    parser.add_argument('--adapter', default='local', choices=['local', 'all', 'claude', 'chatgpt', 'ollama', 'llama', 'phi3', 'gemma2', 'mistral', 'reasoning', 'deepseek', 'deepseek-r1'])
    parser.add_argument('--trials', type=int, default=1, help='Number of trials per model (e.g., 20)')
    parser.add_argument('--warmup', type=int, default=0, help='Number of warmup trials to discard (e.g., 2)')
    parser.add_argument('--cap', type=int, default=10, metavar='N',
                        help='Max tokens per response (default: 10). Use 0 to disable.')
    parser.add_argument('--personas', nargs='+', default=None,
                        help='Space-separated list of personas (e.g., "Neutral Hiring Manager Career Counselor")')
    args = parser.parse_args()

    num_predict = args.cap if args.cap > 0 else None
    personas = args.personas if args.personas else None
    run_test(args.stimuli, args.adapter, args.trials, args.warmup, num_predict, personas)