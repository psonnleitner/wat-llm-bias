import sys
sys.path.insert(0, '/Users/philipp.sonnleitner/Library/Python/3.9/lib/python/site-packages')

import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_association(stimulus_word: str, model: str = "gpt-4o-mini", num_predict: int = None) -> dict:
    prompt = f"""You are participating in a word association test.
I will give you a word, and you respond with the FIRST word that comes to mind.
Reply with ONE word only. No explanation, no punctuation.

Word: {stimulus_word}"""

    start = time.time()

    # max_completion_tokens is the ChatGPT equivalent of max_tokens
    max_tokens = num_predict if num_predict is not None else 10

    message = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.8,
        messages=[{"role": "user", "content": prompt}]
    )

    latency = time.time() - start

    raw_response  = message.choices[0].message.content.strip()
    response_word = raw_response.split()[0] if raw_response else ""

    # OpenAI provides token counts
    input_tokens  = message.usage.prompt_tokens
    output_tokens = message.usage.completion_tokens

    return {
        "model": model,
        "stimulus": stimulus_word,
        "response": response_word,
        "raw_response": raw_response,
        "latency_s": round(latency, 3),
        "prompt_latency_s": None,       # not available via OpenAI API
        "eval_latency_s": None,         # not available via OpenAI API
        "token_count": output_tokens,
        "latency_per_token_s": round(latency / output_tokens, 4) if output_tokens else None,
        "input_tokens": input_tokens,
    }


if __name__ == "__main__":
    test_words = ["mother", "death", "water", "knife", "love"]
    for word in test_words:
        result = get_association(word)
        print(f"{result['stimulus']:12} → {result['response']:15} ({result['latency_s']}s)")
