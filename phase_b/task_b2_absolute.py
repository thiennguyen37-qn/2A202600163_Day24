"""
Task B.2 -- Absolute Scoring with Rubric (7 diem)
Score each answer on a 1-5 rubric across 3 dimensions.
Output: absolute_scores.csv
"""

import sys, os, json, time, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from openai import OpenAI
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, JUDGE_MODEL

PHASE_B_DIR = os.path.dirname(os.path.abspath(__file__))
client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)

RUBRIC = """
Scoring rubric (1-5 scale):
- 5: Excellent — completely correct, detailed, directly addresses the question
- 4: Good — mostly correct with minor omissions
- 3: Adequate — partially correct, some relevant information
- 2: Poor — mostly irrelevant or incorrect
- 1: Fail — completely wrong, off-topic, or no meaningful answer
"""


def score_dimension(question: str, answer: str, dimension: str, desc: str) -> int:
    prompt = f"""You are an expert evaluator. Score this answer on the '{dimension}' dimension.

{RUBRIC}

{dimension} means: {desc}

Question: {question[:300]}
Answer: {answer[:500]}

Reply with ONLY a single integer from 1 to 5:"""

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=5,
            )
            raw = resp.choices[0].message.content.strip()
            nums = re.findall(r"[1-5]", raw)
            if nums:
                return int(nums[0])
            return 3
        except Exception as e:
            if "429" in str(e):
                time.sleep(15 * (attempt + 1))
            else:
                return 3
    return 3


DIMENSIONS = {
    "correctness":   "The answer is factually accurate and free of errors",
    "completeness":  "The answer covers all aspects of the question without missing key points",
    "groundedness":  "The answer is grounded in the retrieved context (not hallucinated)",
}


def main():
    rag_progress = os.path.join(os.path.dirname(PHASE_B_DIR), "phase_a", "rag_progress.json")
    if not os.path.exists(rag_progress):
        print("ERROR: phase_a/rag_progress.json not found.")
        sys.exit(1)

    with open(rag_progress, encoding="utf-8") as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} samples")
    samples = samples[:20]  # Score 20 samples

    progress_path = os.path.join(PHASE_B_DIR, "absolute_progress.json")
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
        ans = s["response"]

        if q in done_qs:
            continue

        scores = {}
        for dim, desc in DIMENSIONS.items():
            sc = score_dimension(q, ans, dim, desc)
            scores[dim] = sc
            time.sleep(0.5)

        avg = sum(scores.values()) / len(scores)
        rows.append({
            "question": q,
            "answer": ans,
            **scores,
            "avg_score": round(avg, 2),
        })
        done_qs.add(q)

        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)

        c = scores["correctness"]
        cm = scores["completeness"]
        g  = scores["groundedness"]
        print(f"  [{i+1}/{len(samples)}] correct={c} complete={cm} grounded={g} avg={avg:.2f}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(PHASE_B_DIR, "absolute_scores.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    print(f"\nDimension averages (out of 5):")
    for dim in DIMENSIONS:
        print(f"  {dim}: {df[dim].mean():.2f}")
    print(f"  overall_avg: {df['avg_score'].mean():.2f}")


if __name__ == "__main__":
    main()
