"""
Task B.1 -- Pairwise Judge Pipeline (8 diem)
Compare RAG answer vs a baseline (direct LLM answer without context).
Output: pairwise_results.csv
"""

import sys, os, json, time, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from openai import OpenAI
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, JUDGE_MODEL, GENERATOR_MODEL

PHASE_B_DIR = os.path.dirname(os.path.abspath(__file__))
client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


def call_llm(prompt: str, model: str = GENERATOR_MODEL, max_tokens: int = 400) -> str:
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if "429" in str(e):
                time.sleep(15 * (attempt + 1))
            else:
                return ""
    return ""


def generate_baseline_answer(question: str) -> str:
    """Direct LLM answer without RAG context."""
    prompt = f"""Answer this question based on your general knowledge. Be concise (2-3 sentences).

Question: {question}

Answer:"""
    return call_llm(prompt)


def judge_pairwise(question: str, answer_a: str, answer_b: str) -> dict:
    """Ask judge to compare answer A (RAG) vs answer B (baseline).
    Returns: {"winner": "A"|"B"|"tie", "reason": str, "score_a": float, "score_b": float}
    """
    prompt = f"""You are an impartial judge evaluating two answers to a question.

Question: {question[:300]}

Answer A (RAG-based): {answer_a[:400]}

Answer B (Direct LLM): {answer_b[:400]}

Evaluate both answers on accuracy, completeness, and relevance.
Reply with ONLY a JSON object in this exact format:
{{"winner": "A or B or tie", "reason": "brief reason in one sentence", "score_a": 0.0-1.0, "score_b": 0.0-1.0}}"""

    raw = call_llm(prompt, model=JUDGE_MODEL, max_tokens=150)
    # Try to parse JSON
    try:
        data = json.loads(raw)
        winner = str(data.get("winner", "tie")).strip().upper()
        if winner not in ("A", "B", "TIE"):
            winner = "tie"
        return {
            "winner": winner,
            "reason": str(data.get("reason", ""))[:200],
            "score_a": min(1.0, max(0.0, float(data.get("score_a", 0.5)))),
            "score_b": min(1.0, max(0.0, float(data.get("score_b", 0.5)))),
        }
    except Exception:
        pass
    # Fallback: look for winner keyword
    raw_lower = raw.lower()
    if '"winner": "a"' in raw_lower or "answer a" in raw_lower and "better" in raw_lower:
        winner = "A"
    elif '"winner": "b"' in raw_lower or "answer b" in raw_lower and "better" in raw_lower:
        winner = "B"
    else:
        winner = "tie"
    # Extract scores
    scores = re.findall(r'"score_[ab]"\s*:\s*([0-9.]+)', raw)
    sa = float(scores[0]) if len(scores) > 0 else 0.5
    sb = float(scores[1]) if len(scores) > 1 else 0.5
    return {"winner": winner, "reason": raw[:200], "score_a": sa, "score_b": sb}


def main():
    rag_progress = os.path.join(os.path.dirname(PHASE_B_DIR), "phase_a", "rag_progress.json")
    if not os.path.exists(rag_progress):
        print("ERROR: phase_a/rag_progress.json not found. Run phase_a tasks first.")
        sys.exit(1)

    with open(rag_progress, encoding="utf-8") as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} RAG answers")

    # Use first 20 samples for pairwise (to limit API calls)
    samples = samples[:20]

    progress_path = os.path.join(PHASE_B_DIR, "pairwise_progress.json")
    if os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            rows = json.load(f)
        done_qs = {r["question"] for r in rows}
        print(f"Resuming: {len(rows)} already done")
    else:
        rows = []
        done_qs = set()

    for i, s in enumerate(samples):
        q   = s["user_input"]
        rag = s["response"]

        if q in done_qs:
            continue

        print(f"  [{i+1}/{len(samples)}] Generating baseline...")
        baseline = generate_baseline_answer(q)
        time.sleep(1)

        print(f"  [{i+1}/{len(samples)}] Judging...")
        result = judge_pairwise(q, rag, baseline)
        time.sleep(1)

        rows.append({
            "question": q,
            "answer_rag": rag,
            "answer_baseline": baseline,
            "winner": result["winner"],
            "reason": result["reason"],
            "score_rag": result["score_a"],
            "score_baseline": result["score_b"],
        })
        done_qs.add(q)

        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)

        print(f"    Winner: {result['winner']} | RAG={result['score_a']:.2f} Base={result['score_b']:.2f}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(PHASE_B_DIR, "pairwise_results.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    rag_wins   = (df["winner"] == "A").sum()
    base_wins  = (df["winner"] == "B").sum()
    ties       = (df["winner"] == "TIE").sum()
    print(f"\nResults: RAG wins={rag_wins} | Baseline wins={base_wins} | Ties={ties}")
    print(f"Avg RAG score:      {df['score_rag'].mean():.3f}")
    print(f"Avg Baseline score: {df['score_baseline'].mean():.3f}")


if __name__ == "__main__":
    main()
