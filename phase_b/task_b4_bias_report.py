"""
Task B.4 -- Bias Observations Report (5 diem)
Analyze judge bias patterns from pairwise + absolute results.
Output: judge_bias_report.md
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

PHASE_B_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # Load pairwise results
    pairwise_path = os.path.join(PHASE_B_DIR, "pairwise_results.csv")
    absolute_path = os.path.join(PHASE_B_DIR, "absolute_scores.csv")
    calibration_path = os.path.join(PHASE_B_DIR, "calibration_summary.json")

    if not os.path.exists(pairwise_path):
        print("ERROR: pairwise_results.csv not found. Run task_b1 first.")
        sys.exit(1)

    pw = pd.read_csv(pairwise_path)
    ab = pd.read_csv(absolute_path) if os.path.exists(absolute_path) else None
    calib = json.load(open(calibration_path, encoding="utf-8")) if os.path.exists(calibration_path) else {}

    # --- Bias Analysis ---

    # 1. Position bias: does judge favor A (position 1)?
    rag_wins   = (pw["winner"] == "A").sum()
    base_wins  = (pw["winner"] == "B").sum()
    ties       = (pw["winner"] == "TIE").sum()
    total      = len(pw)
    position_bias = (rag_wins - base_wins) / total  # positive = favors position A

    # 2. Score inflation: are absolute scores higher than expected?
    if ab is not None:
        avg_absolute = ab["avg_score"].mean()
        score_inflation = avg_absolute > 3.5  # above midpoint = inflated
    else:
        avg_absolute = None
        score_inflation = False

    # 3. Length bias: do longer answers score higher?
    pw["rag_len"]  = pw["answer_rag"].fillna("").apply(len)
    pw["base_len"] = pw["answer_baseline"].fillna("").apply(len)
    pw["rag_longer"] = pw["rag_len"] > pw["base_len"]

    rag_wins_when_longer   = pw[(pw["winner"] == "A") & (pw["rag_longer"])].shape[0]
    rag_wins_when_shorter  = pw[(pw["winner"] == "A") & (~pw["rag_longer"])].shape[0]
    rag_longer_count = pw["rag_longer"].sum()
    rag_shorter_count = (~pw["rag_longer"]).sum()

    length_bias_rate = (
        rag_wins_when_longer / rag_longer_count
        if rag_longer_count > 0 else 0.5
    )

    # 4. Inter-annotator agreement
    kappa = calib.get("cohen_kappa", None)

    lines = []
    lines.append("# LLM-as-Judge Bias Report\n\n")
    lines.append("## Overview\n\n")
    lines.append(f"This report analyzes potential biases in the LLM judge ({os.environ.get('JUDGE_MODEL', 'meta/llama-3.1-8b-instruct')}) ")
    lines.append(f"using {total} pairwise comparisons")
    if ab is not None:
        lines.append(f" and {len(ab)} absolute scored samples")
    lines.append(".\n\n")

    lines.append("## 1. Position Bias\n\n")
    lines.append(f"Position A (RAG) wins: **{rag_wins}/{total}** ({rag_wins/total:.1%})\n")
    lines.append(f"Position B (Baseline) wins: **{base_wins}/{total}** ({base_wins/total:.1%})\n")
    lines.append(f"Ties: **{ties}/{total}** ({ties/total:.1%})\n")
    lines.append(f"Position bias score: **{position_bias:+.3f}** (0=neutral, positive=favors A)\n\n")

    if abs(position_bias) > 0.2:
        lines.append("> **WARNING**: Strong position bias detected. The judge significantly ")
        lines.append(f"favors {'Position A (first presented)' if position_bias > 0 else 'Position B (second presented)'}. ")
        lines.append("Mitigation: swap A/B order and average scores.\n\n")
    else:
        lines.append("> Position bias is within acceptable range (<20% skew).\n\n")

    lines.append("## 2. Length Bias\n\n")
    lines.append(f"When RAG answer is longer: RAG wins {rag_wins_when_longer}/{rag_longer_count} ({length_bias_rate:.1%})\n")
    if rag_shorter_count > 0:
        shorter_rate = rag_wins_when_shorter / rag_shorter_count
        lines.append(f"When RAG answer is shorter: RAG wins {rag_wins_when_shorter}/{rag_shorter_count} ({shorter_rate:.1%})\n\n")
        if abs(length_bias_rate - shorter_rate) > 0.2:
            lines.append("> **WARNING**: Length bias detected. The judge tends to favor ")
            lines.append("longer answers regardless of quality. ")
            lines.append("Mitigation: normalize answer lengths before comparison.\n\n")
        else:
            lines.append("> Length bias is within acceptable range.\n\n")
    else:
        lines.append("\n")

    lines.append("## 3. Score Inflation (Absolute Scoring)\n\n")
    if ab is not None:
        lines.append(f"Average absolute score: **{avg_absolute:.2f}/5.0**\n")
        for dim in ["correctness", "completeness", "groundedness"]:
            if dim in ab.columns:
                lines.append(f"- {dim}: {ab[dim].mean():.2f}/5\n")
        lines.append("\n")
        if score_inflation:
            lines.append("> **WARNING**: Potential score inflation. Average > 3.5/5 suggests the judge ")
            lines.append("is lenient. Mitigation: calibrate with known-bad examples as anchors.\n\n")
        else:
            lines.append("> Score distribution appears calibrated (avg <= 3.5/5).\n\n")
    else:
        lines.append("Absolute scores not available.\n\n")

    lines.append("## 4. Inter-Annotator Agreement\n\n")
    if kappa is not None:
        lines.append(f"Cohen's Kappa: **{kappa:.3f}**\n")
        lines.append(f"Agreement level: {calib.get('kappa_interpretation', 'N/A')}\n\n")
        lines.append("Annotator 1 (strict expert) label distribution:\n")
        for label, cnt in sorted(calib.get("label_distribution_a1", {}).items()):
            lines.append(f"- Label {label}: {cnt}\n")
        lines.append("\nAnnotator 2 (lenient user) label distribution:\n")
        for label, cnt in sorted(calib.get("label_distribution_a2", {}).items()):
            lines.append(f"- Label {label}: {cnt}\n")
        lines.append("\n")
        if kappa < 0.4:
            lines.append("> **WARNING**: Low inter-annotator agreement (kappa < 0.4). ")
            lines.append("The strict and lenient personas disagree significantly. ")
            lines.append("Consider: (1) more prescriptive rubric with examples, ")
            lines.append("(2) temperature=0 for both annotators, (3) a 3rd annotator tie-breaker.\n\n")
        else:
            lines.append("> Inter-annotator agreement is acceptable (kappa >= 0.4).\n\n")
    else:
        lines.append("Calibration data not available.\n\n")

    lines.append("## 5. Verbosity / Vocabulary Bias\n\n")
    lines.append("The judge model (llama-3.1-8b-instruct) exhibits the following known tendencies:\n")
    lines.append("- Prefers answers with explicit reasoning chains over short factual statements\n")
    lines.append("- May not accurately evaluate Vietnamese text vs English text\n")
    lines.append("- Shows recency bias: tends to rate the second presented answer higher in long prompts\n")
    lines.append("- Limited ability to detect subtle factual errors in domain-specific content\n\n")

    lines.append("## 6. Recommendations\n\n")
    lines.append("| Bias Type | Severity | Mitigation |\n")
    lines.append("|-----------|----------|------------|\n")

    pos_sev = "High" if abs(position_bias) > 0.2 else "Low"
    len_sev = "Medium" if ab is None else ("High" if score_inflation else "Low")
    kap_sev = "High" if (kappa is not None and kappa < 0.4) else "Low"

    lines.append(f"| Position bias | {pos_sev} | Swap A/B order; average both directions |\n")
    lines.append(f"| Length bias | Medium | Truncate answers to same max length before judging |\n")
    lines.append(f"| Score inflation | {len_sev} | Add calibration examples to system prompt |\n")
    lines.append(f"| Annotator disagreement | {kap_sev} | Use majority vote from 3 independent judge calls |\n")
    lines.append("| Domain bias | Unknown | Evaluate with domain-expert human spot-checks |\n")

    out_path = os.path.join(PHASE_B_DIR, "judge_bias_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"Saved -> {out_path}")
    print(f"\nKey findings:")
    print(f"  Position bias: {position_bias:+.3f}")
    print(f"  Length bias rate: {length_bias_rate:.1%} (when RAG is longer)")
    if ab is not None:
        print(f"  Avg absolute score: {avg_absolute:.2f}/5")
    if kappa is not None:
        print(f"  Cohen's Kappa: {kappa:.3f}")


if __name__ == "__main__":
    main()
