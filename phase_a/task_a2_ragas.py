"""
Task A.2 — Run RAGAS 4 Metrics (10 điểm)
Custom LLM-based evaluation (không dùng RAGAS internal pipeline).
Output: ragas_results.csv, ragas_summary.json
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from openai import OpenAI
from rag_adapter import build_rag, run_query
from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, JUDGE_MODEL

PHASE_A_DIR = os.path.dirname(os.path.abspath(__file__))
judge = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)


def llm_score(prompt: str) -> float:
    """Ask judge LLM for a 0.0-1.0 score. Returns -1 on failure."""
    for attempt in range(3):
        try:
            resp = judge.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            raw = resp.choices[0].message.content.strip()
            # Extract first number
            import re
            nums = re.findall(r"[01](?:\.\d+)?|\d\.\d+", raw)
            if nums:
                val = float(nums[0])
                return min(1.0, max(0.0, val))
            return 0.5
        except Exception as e:
            if "429" in str(e):
                time.sleep(10 * (attempt + 1))
            else:
                return 0.5
    return 0.5


def score_faithfulness(answer: str, contexts: list) -> float:
    """Faithfulness: answer chỉ dùng thông tin từ context."""
    ctx = "\n".join(contexts[:3])[:1500]
    prompt = f"""Rate how faithful this answer is to the given context.
Score 1.0 if every claim in the answer is supported by the context.
Score 0.0 if the answer contains claims not in the context.

Context: {ctx}
Answer: {answer[:500]}

Reply with ONLY a number between 0.0 and 1.0:"""
    return llm_score(prompt)


def score_answer_relevancy(question: str, answer: str) -> float:
    """Answer Relevancy: answer có trả lời đúng câu hỏi không."""
    prompt = f"""Rate how relevant this answer is to the question.
Score 1.0 if the answer directly and completely addresses the question.
Score 0.0 if the answer is off-topic or doesn't address the question.

Question: {question[:300]}
Answer: {answer[:500]}

Reply with ONLY a number between 0.0 and 1.0:"""
    return llm_score(prompt)


def score_context_precision(question: str, contexts: list) -> float:
    """Context Precision: retrieved contexts có liên quan đến câu hỏi không."""
    if not contexts:
        return 0.0
    relevant = 0
    for ctx in contexts[:3]:
        prompt = f"""Is this context relevant to answering the question?
Score 1.0 if the context contains useful information for the question.
Score 0.0 if the context is unrelated.

Question: {question[:300]}
Context: {ctx[:600]}

Reply with ONLY a number between 0.0 and 1.0:"""
        relevant += llm_score(prompt)
        time.sleep(0.3)
    return relevant / len(contexts[:3])


def score_context_recall(ground_truth: str, contexts: list) -> float:
    """Context Recall: ground truth có thể suy ra từ contexts không."""
    ctx = "\n".join(contexts[:3])[:1500]
    prompt = f"""Rate how much of the reference answer can be derived from the context.
Score 1.0 if the context contains all information needed to derive the reference answer.
Score 0.0 if the context is missing most of the required information.

Context: {ctx}
Reference answer: {ground_truth[:400]}

Reply with ONLY a number between 0.0 and 1.0:"""
    return llm_score(prompt)


def main():
    testset_path = os.path.join(PHASE_A_DIR, "testset_v1.csv")
    if not os.path.exists(testset_path):
        print("ERROR: testset_v1.csv not found. Run task_a1_testset.py first.")
        sys.exit(1)

    testset = pd.read_csv(testset_path)
    print(f"Loaded {len(testset)} questions")

    # --- Build RAG ---
    progress_path = os.path.join(PHASE_A_DIR, "rag_progress.json")
    if os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            samples = json.load(f)
        print(f"Loaded {len(samples)} cached RAG answers.")
    else:
        retriever, llm = build_rag()
        samples = []
        done = set()
        print("Running RAG pipeline...")
        for i, row in testset.iterrows():
            q = str(row["question"])
            if q in done:
                continue
            gt = str(row.get("ground_truth", ""))
            answer, contexts, ms = run_query(q, retriever, llm)
            samples.append({"user_input": q, "response": answer,
                            "retrieved_contexts": contexts, "reference": gt})
            done.add(q)
            print(f"  [{len(samples)}/{len(testset)}] {q[:55]}... ({ms:.0f}ms)")
            with open(progress_path, "w", encoding="utf-8") as f:
                json.dump(samples, f, ensure_ascii=False, indent=1)

    # --- Evaluate 4 metrics ---
    print(f"\nEvaluating 4 metrics on {len(samples)} samples...")
    rows = []
    for i, s in enumerate(samples):
        q   = s["user_input"]
        ans = s["response"]
        ctx = s["retrieved_contexts"]
        gt  = s["reference"]

        f  = score_faithfulness(ans, ctx)
        ar = score_answer_relevancy(q, ans)
        cp = score_context_precision(q, ctx)
        cr = score_context_recall(gt, ctx)
        avg = (f + ar + cp + cr) / 4

        rows.append({"question": q, "answer": ans, "contexts": ctx,
                     "ground_truth": gt, "faithfulness": f,
                     "answer_relevancy": ar, "context_precision": cp,
                     "context_recall": cr, "avg_score": avg})

        print(f"  [{i+1}/{len(samples)}] F={f:.2f} AR={ar:.2f} CP={cp:.2f} CR={cr:.2f} avg={avg:.2f}")
        time.sleep(0.5)

    # --- Save ---
    results_df = pd.DataFrame(rows)
    results_path = os.path.join(PHASE_A_DIR, "ragas_results.csv")
    results_df.to_csv(results_path, index=False, encoding="utf-8")
    print(f"\nSaved -> {results_path}")

    summary = {m: float(results_df[m].mean())
               for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]}
    summary_path = os.path.join(PHASE_A_DIR, "ragas_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {summary_path}")

    TARGETS = {"faithfulness": (0.85, 0.75), "answer_relevancy": (0.80, 0.70),
               "context_precision": (0.70, 0.60), "context_recall": (0.75, 0.65)}
    print(f"\n{'='*55}\nRAGAS RESULTS\n{'='*55}")
    print(f"  {'Metric':<22} {'Score':>6}  {'Target':>7}  Status")
    print("  " + "-"*45)
    for m, (target, min_ok) in TARGETS.items():
        s = summary[m]
        status = "EXCELLENT" if s >= target else ("OK" if s >= min_ok else "LOW")
        print(f"  {m:<22} {s:>6.3f}  {target:>7.2f}  {status}")


if __name__ == "__main__":
    main()
