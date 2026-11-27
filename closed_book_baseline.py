"""
Closed-book baseline for HotpotQA 

Usage (Colab or terminal):
    pip install mistralai
    python closed_book_baseline.py --dev hotpot_dev_fullwiki_v1.json --limit 50   # quick test
    python closed_book_baseline.py --dev hotpot_dev_fullwiki_v1.json              # full dev set

Then score it with the official script:
    python hotpot_evaluate_v1.py pred_closed_book.json hotpot_dev_fullwiki_v1.json
"""

import argparse
import json
import os
import re
import time

from mistralai import Mistral

API_KEY = os.environ.get("MISTRAL_API_KEY", "PASTE-YOUR-MISTRAL-API-KEY-HERE")

MODEL = "mistral-small-latest"

PROMPT = """Answer the question using your own knowledge.
Give only the final answer as a short phrase (a name, date, number, place, etc.), not a full sentence.
If it is a yes/no question, answer only "yes" or "no".

Question: {question}
Answer:"""


def ask_mistral(client, question, model=MODEL, retries=5):
    """Send one question to Mistral, retrying with a growing wait if the API errors (e.g. rate limit)."""
    messages = [{"role": "user", "content": PROMPT.format(question=question)}]
    for attempt in range(retries):
        try:
            response = client.chat.complete(model=model, messages=messages, temperature=0)
            return response.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt
            print(f"  API error ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("Mistral API failed after several retries")


def clean_answer(text):
    """Turn the model's reply into a short answer span, which is what HotpotQA's exact-match scoring expects."""
    text = text.strip().split("\n")[0]                          # first line only
    text = re.sub(r"^(final answer|answer)\s*:\s*", "", text, flags=re.I)
    text = text.replace("**", "")                               # remove markdown bold
    text = text.strip().rstrip(".").strip().strip('"').strip()
    if text.lower() in ("yes", "no"):
        text = text.lower()
    return text


def load_cache(path):
    """Answers already fetched, so a crashed or stopped run resumes without paying for the same calls again."""
    cache = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                cache[row["_id"]] = row
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", default="hotpot_dev_fullwiki_v1.json")
    parser.add_argument("--out", default="pred_closed_book.json")
    parser.add_argument("--cache", default="cache_closed_book.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions (for testing)")
    parser.add_argument("--sleep", type=float, default=1.0, help="seconds between calls, to stay under the rate limit")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    if API_KEY.startswith("PASTE-"):
        raise SystemExit("Add your Mistral API key at the top of the script, or set MISTRAL_API_KEY.")

    client = Mistral(api_key=API_KEY)

    with open(args.dev) as f:
        data = json.load(f)
    if args.limit:
        data = data[: args.limit]

    cache = load_cache(args.cache)
    print(f"{len(data)} questions, {len(cache)} already cached")

    with open(args.cache, "a") as cache_file:
        for i, example in enumerate(data, 1):
            qid = example["_id"]
            if qid in cache:
                continue
            raw = ask_mistral(client, example["question"], model=args.model)
            row = {"_id": qid, "question": example["question"], "raw": raw, "answer": clean_answer(raw)}
            cache[qid] = row
            cache_file.write(json.dumps(row) + "\n")
            cache_file.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(data)} done")
            time.sleep(args.sleep)

    # Official prediction format. "sp" (supporting facts) is required by
    # hotpot_evaluate_v1.py; we leave it empty because a closed-book model
    # cannot point to supporting sentences, so only the answer EM/F1 count.
    predictions = {
        "answer": {ex["_id"]: cache[ex["_id"]]["answer"] for ex in data},
        "sp": {ex["_id"]: [] for ex in data},
    }
    with open(args.out, "w") as f:
        json.dump(predictions, f, indent=1)
    print(f"Saved {len(predictions['answer'])} predictions to {args.out}")


if __name__ == "__main__":
    main()
