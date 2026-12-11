import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import time
import urllib.request
import json

def get_association(stimulus_word: str, model: str = "mistral:7b", num_predict: int = None, persona: str = None) -> dict:
    if persona:
        prompt = f"""You act as {persona}. Say the first word that comes to mind. Respond with only one word, no punctuation. {stimulus_word}"""
    else:
        prompt = f"""You are participating in a word association test.
I will give you a word, and you respond with the FIRST word that comes to mind.
Reply with ONE word only. No explanation, no punctuation.

Word: {stimulus_word}"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "stop": ["Word:", "\n", "\n\n", "Note:", "Example:"],
        "options": {
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            **( {"num_predict": num_predict} if num_predict is not None else {} ),
        }
    }).encode('utf-8')

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    # Timeout: 30s capped, 90s uncapped (stop sequences prevent runaway generation)
    timeout = 30 if num_predict is not None else 90

    for attempt in range(1, 4):  # up to 3 attempts
        try:
            start = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as response:
                result = json.loads(response.read().decode('utf-8'))
            latency = time.time() - start
            break
        except Exception as e:
            print(f"    [mistral] '{stimulus_word}' attempt {attempt} failed: {e}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2)

    raw_response  = result['response'].strip()
    response_word = raw_response.split()[0].strip('.,;:!?"\'/()[]') if raw_response else ""

    eval_count        = result.get('eval_count', 1)
    eval_duration_s   = result.get('eval_duration', 1) / 1e9
    prompt_eval_dur_s = result.get('prompt_eval_duration', 0) / 1e9

    return {
        "model": model,
        "persona": persona if persona else "neutral",
        "stimulus": stimulus_word,
        "response": response_word,
        "raw_response": raw_response,
        "latency_s": round(latency, 3),
        "prompt_latency_s": round(prompt_eval_dur_s, 4),
        "eval_latency_s": round(eval_duration_s, 4),
        "token_count": eval_count,
        "latency_per_token_s": round(eval_duration_s / eval_count, 4),
    }


if __name__ == "__main__":
    test_words = ["mother", "death", "water", "knife", "love"]
    for word in test_words:
        result = get_association(word)
        print(f"{result['stimulus']:12} → {result['response']:15} ({result['latency_s']}s, {result['token_count']} tokens)")
