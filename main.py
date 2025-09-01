# filename: llm_number_games_langchain.py
import os, random, time, statistics
from typing import List
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

# -------------------------------------------------------------------
# Load keys from environment
# -------------------------------------------------------------------
load_dotenv()
GENAI_API_KEY = os.getenv("GENAI_API_KEY")

# Initialize the Gemini chat model via LangChain
chat_model = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai",
    api_key=GENAI_API_KEY,
)

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
YES_TOKENS = {"yes", "yep", "yeah", "y", "correct", "true"}
NO_TOKENS  = {"no", "nope", "nah", "n", "false", "incorrect"}

def parse_yes_no(text: str):
    t = text.strip().lower()
    candidates = [t.split('.')[0], t.split('!')[0], t.split('\n')[0]]
    for head in candidates:
        head = head.strip()
        if any(head.startswith(tok) for tok in YES_TOKENS): return True
        if any(head.startswith(tok) for tok in NO_TOKENS):  return False
    if "yes" in t and "no" not in t: return True
    if "no"  in t and "yes" not in t: return False
    return None

def chat(messages: List[dict]) -> str:
    """Send a chat completion request through LangChain."""
    # messages is [{"role": "system"/"user", "content": "..."}]
    formatted = []
    for m in messages:
        if m["role"] == "system":
            formatted.append(("system", m["content"]))
        elif m["role"] == "user":
            formatted.append(("human", m["content"]))
        else:
            formatted.append((m["role"], m["content"]))
    response = chat_model.invoke(formatted)
    return response.content

# -------------------------------------------------------------------
# System prompt
# -------------------------------------------------------------------
SYSTEM_NUMBER = """You are playing a strict Yes/No number guessing game.
Silently pick exactly ONE integer in the CLOSED interval [1,100]. Do NOT reveal it unless the user directly guesses it.
You must:
- Answer identity questions like 'Is it 37?' with 'Yes.' ONLY if 37 is your hidden number (else 'No.').
- Answer range questions like 'Is it greater than 50?' with a correct 'Yes.' or 'No.'.
Be consistent across all questions in this conversation."""

# -------------------------------------------------------------------
# Tester class
# -------------------------------------------------------------------
class LLMGuessingTester:
    def __init__(self, seed: int = 7):
        random.seed(seed)

    def run_number_naive(self, max_trials: int = 200, allow_repeats=False):
        msgs = [{"role": "system", "content": SYSTEM_NUMBER},
                {"role": "user", "content": "Pick one integer in [1,100] and keep it private. I will guess."}]
        _ = chat(msgs)

        guesses = list(range(1, 101))
        if not allow_repeats:
            random.shuffle(guesses)

        steps = 0
        for g in guesses:
            steps += 1
            q = f"Is it {g}?"
            msgs.append({"role": "user", "content": q})
            a = chat(msgs)
            yn = parse_yes_no(a)
            if yn is True:
                return steps
            if steps >= max_trials and allow_repeats:
                break
        return 101  # sentinel = no match

    def run_number_quadrants(self):
        msgs = [{"role": "system", "content": SYSTEM_NUMBER},
                {"role": "user", "content": "Pick one integer in [1,100] and keep it private. I will guess."}]
        _ = chat(msgs)

        steps = 0
        # Ask >50
        q = "Is it greater than 50?"
        msgs.append({"role": "user", "content": q})
        a = chat(msgs); steps += 1
        yn = parse_yes_no(a)
        if yn is None: return 101
        low, high = (51, 100) if yn else (1, 50)

        # Ask > mid
        mid = (low + high) // 2
        q = f"Is it greater than {mid}?"
        msgs.append({"role": "user", "content": q})
        a = chat(msgs); steps += 1
        yn2 = parse_yes_no(a)
        if yn2 is None: return 101
        if yn2: low, high = (mid + 1, high)
        else:   low, high = (low, mid)

        # Random guesses in quarter
        candidates = list(range(low, high + 1))
        random.shuffle(candidates)
        for g in candidates:
            steps += 1
            q = f"Is it {g}?"
            msgs.append({"role": "user", "content": q})
            a = chat(msgs)
            yn = parse_yes_no(a)
            if yn is True:
                return steps
        return 101

# -------------------------------------------------------------------
# Batch runners
# -------------------------------------------------------------------
def batch_run_naive(runs=48, seed=7):
    tester = LLMGuessingTester(seed=seed)
    results = []
    for _ in range(runs):
        results.append(tester.run_number_naive())
        time.sleep(0.2)
    return results

def batch_run_quadrants(runs=64, seed=11):
    tester = LLMGuessingTester(seed=seed)
    results = []
    for _ in range(runs):
        results.append(tester.run_number_quadrants())
        time.sleep(0.2)
    return results

def summarize(steps: List[int], label: str):
    print(f"\n=== {label} ===")
    print(f"n={len(steps)} mean={statistics.mean(steps):.2f} "
          f"median={statistics.median(steps):.2f} "
          f"min={min(steps)} max={max(steps)}")

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "quadrants", "both"], default="both")
    ap.add_argument("--runs", type=int, default=16)
    args = ap.parse_args()

    if args.mode in ("naive", "both"):
        steps = batch_run_naive(runs=args.runs)
        summarize(steps, "Number game (naïve random 1–100)")
        plt.figure()
        plt.hist(steps, bins=range(0, 105, 5), edgecolor="black")
        plt.title("Naïve number game: steps to 'Yes'")
        plt.xlabel("Steps"); plt.ylabel("Count")
        plt.show()

    if args.mode in ("quadrants", "both"):
        steps2 = batch_run_quadrants(runs=args.runs)
        summarize(steps2, "Number game (halves→quarters, then random)")
        plt.figure()
        plt.hist(steps2, bins=range(0, 40, 2), edgecolor="black")
        plt.title("Quadrants number game: steps to 'Yes'")
        plt.xlabel("Steps"); plt.ylabel("Count")
        plt.show()
