"""
Task B.3 -- Human Calibration with Cohen's Kappa (5 diem)
Simulate human labels and compute inter-annotator agreement.
Output: human_labels.csv
"""

import sys, os, json, time, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import random
from openai import OpenAI
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, JUDGE_MODEL

PHASE_B_DIR = os.path.dirname(os.path.abspath(__file__))
client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


def get_llm_label(question: str, answer: str, persona: str) -> int:
    """Get quality label (1-3) with a specific evaluator persona."""
    prompt = f"""You are {persona}. Rate this answer quality on a scale of 1 to 3:
1 = Poor (wrong, irrelevant, or no useful answer)
2 = Acceptable (partially correct or incomplete)
3 = Good (correct, relevant, complete)

Question: {question[:250]}
Answer: {answer[:400]}

Reply with ONLY the number 1, 2, or 3:"""

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,  # slight variation for persona difference
                max_tokens=5,
            )
            raw = resp.choices[0].message.content.strip()
            nums = re.findall(r"[1-3]", raw)
            if nums:
                return int(nums[0])
            return 2
        except Exception as e:
            if "429" in str(e):
                time.sleep(15 * (attempt + 1))
            else:
                return 2
    return 2


def cohen_kappa(labels1: list, labels2: list, categories: list) -> float:
    """Compute Cohen's kappa for two annotators."""
    n = len(labels1)
    if n == 0:
        return 0.0

    # Observed agreement
    po = sum(1 for a, b in zip(labels1, labels2) if a == b) / n

    # Expected agreement
    pe = 0.0
    for cat in categories:
        p1 = labels1.count(cat) / n
        p2 = labels2.count(cat) / n
        pe += p1 * p2

    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def main():
    rag_progress = os.path.join(os.path.dirname(PHASE_B_DIR), "phase_a", "rag_progress.json")
    if not os.path.exists(rag_progress):
        print("ERROR: phase_a/rag_progress.json not found.")
        sys.exit(1)

    with open(rag_progress, encoding="utf-8") as f:
        samples = json.load(f)
    samples = samples[:15]  # Use 15 samples for calibration
    print(f"Calibrating on {len(samples)} samples")

    progress_path = os.path.join(PHASE_B_DIR, "human_progress.json")
    if os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            rows = json.load(f)
        done_qs = {r["question"] for r in rows}
        print(f"Resuming: {len(rows)} done")
    else:
        rows = []
        done_qs = set()

    personas = [
        "a strict technical expert who values precision and completeness",
        "a lenient end-user who cares mainly about practical usefulness",
    ]

    for i, s in enumerate(samples):
        q   = s["user_input"]
        ans = s["response"]

        if q in done_qs:
            continue

        label1 = get_llm_label(q, ans, personas[0])
        time.sleep(1)
        label2 = get_llm_label(q, ans, personas[1])
        time.sleep(1)

        rows.append({
            "question": q,
            "answer": ans,
            "annotator_1_label": label1,   # strict expert
            "annotator_2_label": label2,   # lenient user
            "agree": label1 == label2,
        })
        done_qs.add(q)

        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)

        print(f"  [{i+1}/{len(samples)}] expert={label1} user={label2} agree={label1==label2}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(PHASE_B_DIR, "human_labels.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    labels1 = df["annotator_1_label"].tolist()
    labels2 = df["annotator_2_label"].tolist()
    kappa = cohen_kappa(labels1, labels2, [1, 2, 3])
    agreement = df["agree"].mean()

    print(f"\nInter-annotator agreement: {agreement:.1%}")
    print(f"Cohen's Kappa: {kappa:.3f}")

    kappa_interp = (
        "almost perfect (>0.8)" if kappa > 0.8 else
        "substantial (0.6-0.8)" if kappa > 0.6 else
        "moderate (0.4-0.6)"   if kappa > 0.4 else
        "fair (0.2-0.4)"       if kappa > 0.2 else
        "slight or poor (<0.2)"
    )
    print(f"Agreement level: {kappa_interp}")

    # Save kappa to a summary
    summary = {
        "n_samples": len(df),
        "raw_agreement": float(agreement),
        "cohen_kappa": round(kappa, 4),
        "kappa_interpretation": kappa_interp,
        "annotator_1": "strict technical expert",
        "annotator_2": "lenient end-user",
        "label_distribution_a1": df["annotator_1_label"].value_counts().to_dict(),
        "label_distribution_a2": df["annotator_2_label"].value_counts().to_dict(),
    }
    summary_path = os.path.join(PHASE_B_DIR, "calibration_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {summary_path}")


if __name__ == "__main__":
    main()
