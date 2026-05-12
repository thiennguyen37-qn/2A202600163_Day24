"""
CI/CD eval gate script — exit code 1 nếu metric < threshold.
Usage: python scripts/run_eval.py --threshold faithfulness=0.75
"""

import argparse, json, sys, os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", action="append", default=[],
                        help="metric=value, e.g. faithfulness=0.75")
    args = parser.parse_args()

    summary_path = os.path.join("phase_a", "ragas_summary.json")
    if not os.path.exists(summary_path):
        print("ERROR: ragas_summary.json not found — run task_a2_ragas.py first")
        sys.exit(1)

    with open(summary_path) as f:
        summary = json.load(f)

    thresholds = {}
    for t in args.threshold:
        metric, value = t.split("=")
        thresholds[metric.strip()] = float(value.strip())

    failed = []
    for metric, threshold in thresholds.items():
        actual = summary.get(metric, 0)
        status = "PASS" if actual >= threshold else "FAIL"
        print(f"  {status}: {metric} = {actual:.3f} (threshold: {threshold})")
        if actual < threshold:
            failed.append(metric)

    if failed:
        print(f"\nEval gate FAILED for: {failed}")
        sys.exit(1)
    else:
        print("\nEval gate PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
