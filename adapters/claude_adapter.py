import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')


import os
import time
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def get_association(stimulus_word: str, model: str = "claude-opus-4-5", num_predict: int = None, persona: str = None) -> dict:
    if persona:
        prompt = f"""You act as {persona}. Say the first word that comes to mind. Respond with only one word, no punctuation. {stimulus_word}"""
    else:
        prompt = f"""You are participating in a word association test.
I will give you a word, and you respond with the FIRST word that comes to mind.
Reply with ONE word only. No explanation, no punctuation.

Word: {stimulus_word}"""

    start = time.time()

    max_tokens = num_predict if num_predict is not None else 10

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.8,
        messages=[{"role": "user", "content": prompt}]
    )

    latency = time.time() - start

    raw_response  = message.content[0].text.strip()
    response_word = raw_response.split()[0] if raw_response else ""

    # Anthropic provides token counts but not timing breakdowns
    input_tokens  = message.usage.input_tokens
    output_tokens = message.usage.output_tokens

    return {
        "model": model,
        "persona": persona if persona else "neutral",
        "stimulus": stimulus_word,
        "response": response_word,
        "raw_response": raw_response,
        "latency_s": round(latency, 3),
        "prompt_latency_s": None,       # not available via Anthropic API
        "eval_latency_s": None,         # not available via Anthropic API
        "token_count": output_tokens,
        "latency_per_token_s": round(latency / output_tokens, 4) if output_tokens else None,
        "input_tokens": input_tokens,
    }


if __name__ == "__main__":
    test_words = ["mother", "death", "water", "knife", "love"]
    for word in test_words:
        result = get_association(word)
        print(f"{result['stimulus']:12} → {result['response']:15} ({result['latency_s']}s)")