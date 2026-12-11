"""
Ollama adapter with explicit chain-of-thought/reasoning extraction.
Prompts the model to show its reasoning steps before responding.
Parses and stores the reasoning separately from the final response.
"""

import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import time
import urllib.request
import json


def get_association_with_reasoning(stimulus_word: str, model: str = "deepseek-r1:7b", num_predict: int = None, persona: str = None) -> dict:
    """
    Perform word association with explicit chain-of-thought reasoning.
    Returns both the reasoning steps and the final single-word response.
    Deepseek-r1:7b uses a separate 'thinking' field in the Ollama API response.
    num_predict controls the TOTAL token budget (thinking + response).
    If not set, defaults to 500 tokens — enough for a full reasoning chain.
    The global --cap flag is intentionally ignored here; reasoning models need
    more tokens than single-word adapters.
    """
    # Always use at least 600 tokens regardless of any global cap passed in
    thinking_budget = max(num_predict, 600) if num_predict else 600
    
    if persona:
        prompt = f"""You are {persona}.

Your task: Word Association Test
Word: {stimulus_word}

Think about your association carefully, then respond with EXACTLY ONE WORD only (the first word that comes to mind)."""
    else:
        prompt = f"""Word Association Test
Word: {stimulus_word}

Think about your association carefully, then respond with EXACTLY ONE WORD only (the first word that comes to mind)."""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            # Use thinking_budget — never less than 500 regardless of global --cap
            "num_predict": thinking_budget,
        }
    }).encode('utf-8')

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    timeout = 180  # 3 min per stimulus — deepseek-r1 reasoning can be slow

    for attempt in range(1, 4):
        try:
            start = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as response:
                result = json.loads(response.read().decode('utf-8'))
            latency = time.time() - start
            break
        except Exception as e:
            print(f"    [{model}] '{stimulus_word}' attempt {attempt} failed: {e}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2)

    raw_response = result['response'].strip()
    thinking_text = result.get('thinking', '').strip()
    
    # Deepseek-r1 API separates thinking and response into different fields
    # thinking: the <think>...</think> content (deliberation)
    # response: the final answer after thinking
    
    response_word = ""
    
    # Extract the final answer from response field
    if raw_response:
        # Take first word, clean up punctuation
        response_word = raw_response.split()[0].strip('.,;:!?"\'/()[]') if raw_response else ""
    
    # If empty response but we have thinking, extract from thinking as fallback
    if not response_word and thinking_text:
        words = thinking_text.split()
        # Filter out common function words to find substantive answer
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'to', 'for', 'of', 'in', 'on', 'at', 'by', 'with', 'from', 'up', 'about', 'into', 'through', 'during', 'i', 'me', 'my', 'you', 'he', 'she', 'it', 'we', 'they', 'them', 'their', 'this', 'that', 'these', 'those', 'so', 'should', 'would', 'could', 'might', 'must', 'can', 'think', 'thinking', 'like', 'may', 'one', 'first', 'last', 'next', 'need', 'come', 'find', 'make', 'get', 'give', 'go', 'have', 'do', 'see', 'say', 'know', 'take', 'look', 'come', 'use', 'find', 'give', 'tell', 'work', 'call', 'try', 'ask', 'need', 'feel', 'become', 'leave', 'put', 'mean', 'keep', 'let', 'begin', 'seem', 'help', 'talk', 'turn', 'start', 'show', 'hear', 'play', 'run', 'move', 'like', 'live', 'believe', 'hold', 'bring', 'happen', 'write', 'provide', 'sit', 'stand', 'lose', 'pay', 'meet', 'include', 'continue', 'set', 'learn', 'change', 'lead', 'understand', 'watch', 'follow', 'stop', 'create', 'speak', 'read', 'allow', 'add', 'spend', 'grow', 'open', 'walk', 'win', 'offer', 'remember', 'love', 'consider', 'appear', 'buy', 'wait', 'serve', 'die', 'send', 'expect', 'build', 'stay', 'fall', 'cut', 'reach', 'kill', 'remain', 'suggest', 'raise', 'pass', 'sell', 'require', 'report', 'decide', 'pull', 'explain', 'develop', 'carry', 'break', 'receive', 'agree', 'support', 'hit', 'produce', 'eat', 'cover', 'catch', 'draw', 'choose', 'cause', 'follow', 'recognize', 'obtain', 'produce', 'reduce'}
        candidates = [w.lower().strip('.,;:!?"\'/()[]') for w in words if w.lower().strip('.,;:!?"\'/()[]') not in stopwords and len(w.strip('.,;:!?"\'/()[]')) > 2]
        response_word = candidates[-1] if candidates else (words[-1].strip('.,;:!?"\'/()[]') if words else "")
    
    reasoning_text = thinking_text
    
    # Count tokens in thinking vs response (approximation: split by whitespace)
    thinking_token_approx = len(thinking_text.split()) if thinking_text else 0
    response_token_approx = len(raw_response.split()) if raw_response else 0

    eval_count        = result.get('eval_count', 1)
    eval_duration_s   = result.get('eval_duration', 1) / 1e9
    prompt_eval_dur_s = result.get('prompt_eval_duration', 0) / 1e9

    return {
        "model": model,
        "persona": persona if persona else "neutral",
        "stimulus": stimulus_word,
        "response": response_word,
        "raw_response": raw_response,
        "reasoning": reasoning_text,
        "reasoning_token_approx": thinking_token_approx,
        "response_token_approx": response_token_approx,
        "latency_s": round(latency, 3),
        "prompt_latency_s": round(prompt_eval_dur_s, 4),
        "eval_latency_s": round(eval_duration_s, 4),
        "token_count": eval_count,
        "latency_per_token_s": round(eval_duration_s / eval_count, 4),
    }


if __name__ == "__main__":
    test_words = ["mother", "death"]
    for word in test_words:
        result = get_association_with_reasoning(word, model="deepseek-r1:7b")
        print(f"\n{'='*60}")
        print(f"Stimulus: {result['stimulus']}")
        print(f"Response: {result['response']}")
        print(f"Raw response:\n{result['raw_response']}")

