"""
LLM GENERATOR AGENT (Claude).
Unlike a blind brute-force search, the agent REASONS: it comes up with an economic
hypothesis about the market and translates it into our DSL signal {feature, op, threshold}.

Structured output guarantees that the response strictly follows our format rather than being free text.
"""
import os
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel
import anthropic

load_dotenv()  # picks up the key from the .env file

# --- which features the agent is allowed to use (ours, from features.py) ---
ALLOWED = ["return_1d", "momentum_10", "price_vs_ma30"]

# --- response shape: the agent MUST return exactly this (structured output) ---
class Hypothesis(BaseModel):
    rationale: str                                        # economic justification (why)
    feature: Literal["return_1d", "momentum_10", "price_vs_ma30"]
    op: Literal[">", "<"]
    threshold: float

class Hypotheses(BaseModel):
    hypotheses: List[Hypothesis]

SYSTEM = """You are a quant researcher at a systematic hedge fund.
Your task: propose FALSIFIABLE hypotheses about the mechanisms of the bitcoin market
(daily BTC/USDT candles), each as a trading signal in our DSL.

Available features (only these):
- return_1d:     daily return, as a fraction (e.g. 0.02 = +2% per day). Threshold range ~[-0.06, 0.06].
- momentum_10:   return over 10 days, as a fraction. Threshold range ~[-0.15, 0.15].
- price_vs_ma30: how far the price is above/below the 30-day moving average, as a fraction. Range ~[-0.15, 0.15].

Signal = {feature, op (">" or "<"), threshold}. Meaning: "be in the market (buy) when feature op threshold".

Requirements:
- Each hypothesis must rely on a concrete mechanism (momentum/herding, reversal after
  oversold conditions, trend following, etc.), not on randomness.
- In the rationale field, briefly (1-2 sentences) explain the ECONOMIC logic.
- Propose DIFFERENT ideas (different features and directions), not variations of one.
- Be skeptical: these are candidates to be tested, not established truths."""

def generate(n: int = 5, memory_note: str = None) -> List[Hypothesis]:
    """
    Asks Claude for n hypotheses and returns them as a list of objects.
    memory_note (optional): text about past experience — what has already been tried and failed.
    """
    client = anthropic.Anthropic()  # the key is taken from the environment (.env)

    user_msg = f"Propose {n} different falsifiable hypotheses about BTC."
    if memory_note:
        user_msg += (
            "\n\nHere is what has already been tested and what the results were "
            "(is = in-sample Sharpe, oos = out-of-sample Sharpe; survives only if both > 0.5):\n"
            + memory_note +
            "\n\nDo not repeat thresholds that have already been tested. Propose DIFFERENT ideas or different thresholds. "
            "In the rationale, explain why the previous approaches might have failed and what NEW angle you are trying."
        )

    resp = client.messages.parse(
        model="claude-opus-4-8",
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
        output_format=Hypotheses,
    )
    # how many tokens were spent (useful for tracking cost)
    u = resp.usage
    print(f"[tokens spent: input {u.input_tokens}, output {u.output_tokens}]\n")
    return resp.parsed_output.hypotheses

def main():
    # friendly key check
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key or not key.startswith("sk-ant-"):
        print("Key is not set. Open the .env file and enter your Anthropic key after the '='.")
        return

    try:
        hyps = generate(5)
    except anthropic.AuthenticationError:
        print("Invalid key. Check .env — it should contain a working Anthropic key.")
        return

    print("=== Hypotheses from the LLM agent ===\n")
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}
        print(f"{i}. {h.rationale}")
        print(f"   -> signal: {signal}\n")

if __name__ == "__main__":
    main()
