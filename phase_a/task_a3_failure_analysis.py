"""
Task A.3 — Failure Cluster Analysis (12 diem)
Output: failure_analysis.md
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

PHASE_A_DIR = os.path.dirname(os.path.abspath(__file__))


def classify_failure(row) -> str:
    """Rule-based cluster assignment."""
    f  = row["faithfulness"]
    ar = row["answer_relevancy"]
    cp = row["context_precision"]
    cr = row["context_recall"]

    # C1: retrieval failure -- context not relevant and recall is low
    if cp < 0.4 and cr < 0.4:
        return "C1_retrieval_failure"
    # C2: faithfulness / hallucination -- low faithfulness despite decent context
    if f < 0.4 and (cp >= 0.4 or cr >= 0.4):
        return "C2_hallucination"
    # C3: relevancy -- answer doesn't address the question
    if ar < 0.4:
        return "C3_answer_irrelevant"
    # C4: partial -- scores are mediocre across the board
    if row["avg_score"] < 0.55:
        return "C4_partial_failure"
    return "OK"


def main():
    results_path = os.path.join(PHASE_A_DIR, "ragas_results.csv")
    if not os.path.exists(results_path):
        print("ERROR: ragas_results.csv not found. Run task_a2_ragas.py first.")
        sys.exit(1)

    df = pd.read_csv(results_path)
    print(f"Loaded {len(df)} rows from ragas_results.csv")

    # Bottom 10 by avg_score
    bottom10 = df.nsmallest(10, "avg_score").reset_index(drop=True)
    print(f"\nBottom 10 samples (avg_score range: {bottom10['avg_score'].min():.3f} - {bottom10['avg_score'].max():.3f})")

    # Classify all rows
    df["failure_cluster"] = df.apply(classify_failure, axis=1)
    cluster_counts = df["failure_cluster"].value_counts()
    print("\nCluster distribution (all 50):")
    for c, n in cluster_counts.items():
        print(f"  {c}: {n}")

    # Bottom 10 clusters
    bottom10["failure_cluster"] = bottom10.apply(classify_failure, axis=1)

    # Compute per-cluster averages
    cluster_avgs = df.groupby("failure_cluster")[
        ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "avg_score"]
    ].mean().round(3)

    # ---- Write failure_analysis.md ----
    lines = []
    lines.append("# Failure Analysis Report\n")
    lines.append("## Summary\n")
    lines.append(f"- Total samples evaluated: {len(df)}\n")
    lines.append(f"- Overall avg score: {df['avg_score'].mean():.3f}\n")

    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        lines.append(f"- {m}: {df[m].mean():.3f}\n")

    lines.append("\n## Failure Cluster Definitions\n")
    lines.append("| Cluster | Description | Count |\n")
    lines.append("|---------|-------------|-------|\n")
    defs = {
        "C1_retrieval_failure": "Context not retrieved (CP<0.4 AND CR<0.4) -- retriever cannot find relevant chunks",
        "C2_hallucination":     "Low faithfulness despite available context -- LLM generates unsupported claims",
        "C3_answer_irrelevant": "Answer does not address the question (AR<0.4)",
        "C4_partial_failure":   "Mediocre scores across all metrics -- avg<0.55",
        "OK":                   "Acceptable performance -- avg>=0.55 and no single critical failure",
    }
    for c, desc in defs.items():
        cnt = cluster_counts.get(c, 0)
        lines.append(f"| {c} | {desc} | {cnt} |\n")

    lines.append("\n## Per-Cluster Score Averages\n")
    lines.append("| Cluster | Faithfulness | Ans.Rel | Ctx.Prec | Ctx.Rec | Avg |\n")
    lines.append("|---------|-------------|---------|----------|---------|-----|\n")
    for cluster, row in cluster_avgs.iterrows():
        lines.append(
            f"| {cluster} | {row['faithfulness']:.3f} | {row['answer_relevancy']:.3f} | "
            f"{row['context_precision']:.3f} | {row['context_recall']:.3f} | {row['avg_score']:.3f} |\n"
        )
    lines.append("\n")

    lines.append("## Bottom 10 Samples\n")
    lines.append("| # | Question (truncated) | F | AR | CP | CR | Avg | Cluster |\n")
    lines.append("|---|----------------------|---|----|----|----|----|--------|\n")
    for i, row in bottom10.iterrows():
        q = str(row["question"])[:60].replace("|", "/")
        lines.append(
            f"| {i+1} | {q}... | {row['faithfulness']:.2f} | "
            f"{row['answer_relevancy']:.2f} | {row['context_precision']:.2f} | "
            f"{row['context_recall']:.2f} | {row['avg_score']:.2f} | "
            f"{row['failure_cluster']} |\n"
        )

    lines.append("\n## Root Cause Analysis\n")

    c1 = cluster_counts.get("C1_retrieval_failure", 0)
    c2 = cluster_counts.get("C2_hallucination", 0)
    c3 = cluster_counts.get("C3_answer_irrelevant", 0)
    c4 = cluster_counts.get("C4_partial_failure", 0)
    total_fail = c1 + c2 + c3 + c4

    lines.append(f"""
### C1 -- Retrieval Failure ({c1} samples, {c1/len(df)*100:.0f}%)
**Symptoms**: Context Precision < 0.4 AND Context Recall < 0.4.
**Root cause**: The FAISS retriever returns chunks that do not contain the answer.
This happens with multi-context or reasoning questions that span multiple documents,
or when query keywords do not match the indexed chunk vocabulary.
**Recommended fix**:
- Increase `k` from 3 to 5 in `vectorstore.as_retriever(search_kwargs={{"k": 5}})`
- Use hybrid search (BM25 + dense) to improve keyword recall
- Add metadata filtering to restrict retrieval to relevant document sections

### C2 -- Hallucination / Faithfulness Failure ({c2} samples, {c2/len(df)*100:.0f}%)
**Symptoms**: Faithfulness < 0.4 despite context being retrieved.
**Root cause**: The LLM generates claims not supported by the retrieved context,
especially when context is ambiguous or only partially relevant.
**Recommended fix**:
- Strengthen the system prompt: add explicit "DO NOT use information outside the context" instruction
- Use Chain-of-Thought prompting to ground each claim to a specific context sentence
- Post-process: reject answers with faithfulness < 0.5 and retry with stricter prompt

### C3 -- Answer Irrelevancy ({c3} samples, {c3/len(df)*100:.0f}%)
**Symptoms**: Answer Relevancy < 0.4 -- the model responds with "no information found"
or generic fallback text instead of a direct answer.
**Root cause**: The system prompt aggressively instructs the model to say
"Khong tim thay thong tin trong tai lieu" when context is insufficient,
resulting in non-answers that score 0 on relevancy.
**Recommended fix**:
- Rewrite system prompt to attempt a best-effort answer even with partial context
- Add a retrieval confidence threshold: only trigger "no info" fallback if all
  retrieved chunks have cosine similarity < 0.6
- Consider query rewriting (HyDE) to improve retrieval before falling back

### C4 -- Partial Failure ({c4} samples, {c4/len(df)*100:.0f}%)
**Symptoms**: All metrics are mediocre (avg < 0.55) without a single dominant failure.
**Root cause**: Borderline retrieval + borderline faithfulness compound into poor overall quality.
**Recommended fix**: Apply C1 and C2 fixes together; these samples improve with better retrieval.

### Overall ({total_fail}/{len(df)} samples failing, {total_fail/len(df)*100:.0f}%)
The primary failure mode is C1 (retrieval failure), where the FAISS retriever cannot
surface relevant chunks. The secondary failure mode is C3 (answer irrelevancy), triggered
by the overly conservative "no info" fallback in the system prompt.
""")

    lines.append("## Recommendations Priority\n")
    lines.append(
        "1. **Increase retrieval k** (quick win -- no retraining needed)\n"
        "2. **Soften 'no info' fallback** -- attempt partial answer instead\n"
        "3. **Add BM25 hybrid retrieval** for keyword-heavy questions\n"
        "4. **Stricter faithfulness prompt** to reduce hallucination on ambiguous context\n"
    )

    out_path = os.path.join(PHASE_A_DIR, "failure_analysis.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"\nSaved -> {out_path}")
    print("\nFailure cluster summary:")
    for c, n in cluster_counts.items():
        print(f"  {c}: {n} ({n/len(df)*100:.0f}%)")


if __name__ == "__main__":
    main()
