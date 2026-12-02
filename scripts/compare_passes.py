"""
scripts/compare_passes.py

Comparative Assessment Utility for 1-Pass vs 2-Pass VLM Refinement.

Usage Examples:
  # Analyze Pass 1 vs Pass 2 within a single 2-pass run directory
  python scripts/compare_passes.py --run runs/run_20260803_1900

  # Compare two separate run directories (e.g. 1-Pass run vs 2-Pass run)
  python scripts/compare_passes.py --run1 runs/run_20260803_1652 --run2 runs/run_20260803_1735

  # Save comparative report as Markdown table for thesis insertion
  python scripts/compare_passes.py --run runs/run_20260803_1900 --md
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from typing import Dict, Any, List

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comparative Assessment Utility for 1-Pass vs 2-Pass VLM Refinement."
    )
    parser.add_argument(
        "-r", "--run",
        type=str,
        help="Path to a single 2-Pass run directory containing pass1 and pass2 predictions in predictions.json"
    )
    parser.add_argument(
        "--run1",
        type=str,
        help="Path to 1-Pass baseline run directory (e.g. 'runs/run_20260803_1652')"
    )
    parser.add_argument(
        "--run2",
        type=str,
        help="Path to 2-Pass refined run directory (e.g. 'runs/run_20260803_1735')"
    )
    parser.add_argument(
        "--md", "--markdown",
        action="store_true",
        help="Output comparative report in GitHub Markdown format for thesis insertion"
    )
    return parser.parse_args()


def load_run_data(run_dir: str) -> tuple:
    met_path = os.path.join(run_dir, "metrics.txt")
    pred_path = os.path.join(run_dir, "predictions.json")

    if not os.path.exists(met_path) or not os.path.exists(pred_path):
        raise FileNotFoundError(f"Missing metrics.txt or predictions.json in: {run_dir}")

    with open(met_path, 'r', encoding='utf-8') as f:
        metrics = json.load(f)

    with open(pred_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)

    return metrics, predictions


def check_is_correct(pred: str, ground_truth: str) -> bool:
    acceptable = [x.strip() for x in str(ground_truth).split(';')]
    return str(pred).strip() in acceptable


def analyze_single_run(preds: List[Dict]):
    """Analyzes pass1 vs pass2 predictions within a single run's predictions.json."""
    corrected = []
    regressed = []
    unchanged_correct = []
    unchanged_wrong = []
    pass1_records = []
    pass2_records = []

    for item in preds:
        f = item.get("frame_name", "")
        gt = item.get("ground_truth", "")
        p1 = item.get("pass1_prediction") or item.get("prediction", "")
        p2 = item.get("prediction", "")
        p2_trig = item.get("pass2_triggered", False)

        c1 = check_is_correct(p1, gt)
        c2 = check_is_correct(p2, gt)

        pass1_records.append({"frame_name": f, "prediction": p1, "ground_truth": gt})
        pass2_records.append({"frame_name": f, "prediction": p2, "ground_truth": gt})

        rec = {"frame": f, "gt": gt, "pass1": p1, "pass2": p2, "pass2_triggered": p2_trig}

        if not c1 and c2:
            corrected.append(rec)
        elif c1 and not c2:
            regressed.append(rec)
        elif c1 and c2:
            unchanged_correct.append(rec)
        else:
            unchanged_wrong.append(rec)

    return {
        "total_compared": len(preds),
        "pass1_records": pass1_records,
        "pass2_records": pass2_records,
        "corrected": corrected,
        "regressed": regressed,
        "unchanged_correct": unchanged_correct,
        "unchanged_wrong": unchanged_wrong,
        "net_correction_delta": len(corrected) - len(regressed)
    }


def analyze_two_runs(preds1: List[Dict], preds2: List[Dict]):
    df1 = pd.DataFrame(preds1).set_index('frame_name')
    df2 = pd.DataFrame(preds2).set_index('frame_name')

    common_frames = df1.index.intersection(df2.index)

    corrected = []
    regressed = []
    unchanged_correct = []
    unchanged_wrong = []

    for f in common_frames:
        gt = df1.loc[f, 'ground_truth']
        p1 = df1.loc[f, 'prediction']
        p2 = df2.loc[f, 'prediction']

        c1 = check_is_correct(p1, gt)
        c2 = check_is_correct(p2, gt)

        item = {"frame": f, "gt": gt, "pass1": p1, "pass2": p2}

        if not c1 and c2:
            corrected.append(item)
        elif c1 and not c2:
            regressed.append(item)
        elif c1 and c2:
            unchanged_correct.append(item)
        else:
            unchanged_wrong.append(item)

    return {
        "total_compared": len(common_frames),
        "corrected": corrected,
        "regressed": regressed,
        "unchanged_correct": unchanged_correct,
        "unchanged_wrong": unchanged_wrong,
        "net_correction_delta": len(corrected) - len(regressed)
    }


def compute_metrics_dict(records: List[Dict]) -> Dict:
    df = pd.DataFrame(records)
    base_classes = ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]
    total = len(df)
    if total == 0:
        return {"accuracy": 0.0, "weighted avg": {"f1-score": 0.0}}

    correct = sum(1 for _, row in df.iterrows() if check_is_correct(row['prediction'], row['ground_truth']))
    acc = correct / total

    from sklearn.metrics import classification_report
    y_true = []
    y_pred = []
    for _, row in df.iterrows():
        p = str(row['prediction'])
        acceptable = [x.strip() for x in str(row['ground_truth']).split(';')]
        y_true.append(p if p in acceptable else acceptable[0])
        y_pred.append(p)

    rep = classification_report(y_true, y_pred, labels=base_classes, output_dict=True, zero_division=0)
    rep['raw_accuracy'] = acc
    return rep


def print_comparison_report(run1_label: str, met1: Dict, run2_label: str, met2: Dict, ref_analysis: Dict, as_md: bool = False):
    acc1 = met1.get("raw_accuracy", met1.get("accuracy", 0.0))
    acc2 = met2.get("raw_accuracy", met2.get("accuracy", 0.0))
    delta_acc = (acc2 - acc1) * 100

    f1_1 = met1.get("weighted avg", {}).get("f1-score", 0.0)
    f1_2 = met2.get("weighted avg", {}).get("f1-score", 0.0)
    delta_f1 = f1_2 - f1_1

    lat1 = met1.get("average_latency_ms", 0.0)
    lat2 = met2.get("average_latency_ms", 0.0)
    delta_lat = lat2 - lat1
    lat_factor = lat2 / lat1 if lat1 > 0 else 1.0

    if as_md:
        print("# Comparative Assessment: Single-Pass vs. Two-Pass Refinement\n")
        print("| Metric | Single-Pass (Pass 1) | Two-Pass Refined (Pass 2) | Absolute Delta (Δ) | Impact |")
        print("|:---|:---:|:---:|:---:|:---:|")
        print(f"| **Overall Accuracy** | {acc1*100:.2f}% | {acc2*100:.2f}% | **{delta_acc:+.2f}%** | {'Improvement' if delta_acc > 0 else 'Regression' if delta_acc < 0 else 'Neutral'} |")
        print(f"| **Weighted F1-Score** | {f1_1:.4f} | {f1_2:.4f} | **{delta_f1:+.4f}** | {'Improvement' if delta_f1 > 0 else 'Regression' if delta_f1 < 0 else 'Neutral'} |")
        print(f"| **Average Net Latency** | {lat1:.0f} ms | {lat2:.0f} ms | **+{delta_lat:.0f} ms** ({lat_factor:.2f}x compute) | Cost Increase |")
        print(f"| **Corrected Errors (Fixed)** | — | {len(ref_analysis['corrected'])} frames | — | Net Recovery: **+{ref_analysis['net_correction_delta']}** |")
        print(f"| **Regressed Errors (Damaged)** | — | {len(ref_analysis['regressed'])} frames | — | Risk Ratio |")
        print("\n## Per-Class F1 Comparison\n")
        print("| Class | Pass 1 F1 | Pass 2 F1 | Delta (Δ) |")
        print("|:---|:---:|:---:|:---:|")
        for cls in ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]:
            f1_c1 = met1.get(cls, {}).get("f1-score", 0.0)
            f1_c2 = met2.get(cls, {}).get("f1-score", 0.0)
            print(f"| `{cls}` | {f1_c1:.4f} | {f1_c2:.4f} | **{f1_c2 - f1_c1:+.4f}** |")
        return

    print("\n" + "=" * 90)
    print(" 1-PASS vs 2-PASS REFINEMENT COMPARATIVE ASSESSMENT REPORT")
    print("=" * 90)
    print(f" Baseline (Pass 1) : {run1_label}")
    print(f" Refined (Pass 2)  : {run2_label}")
    print("-" * 90)

    print("\n[KEY PERFORMANCE METRICS]")
    print(f" Accuracy           : Pass 1 = {acc1*100:.2f}%  |  Pass 2 = {acc2*100:.2f}%  |  Delta = {delta_acc:+.2f}%")
    print(f" Weighted F1        : Pass 1 = {f1_1:.4f}   |  Pass 2 = {f1_2:.4f}   |  Delta = {delta_f1:+.4f}")
    if lat1 > 0:
        print(f" Avg Net Latency    : Pass 1 = {lat1:.0f} ms    |  Pass 2 = {lat2:.0f} ms    |  Cost  = +{delta_lat:.0f} ms ({lat_factor:.2f}x)")

    print("\n[REFINEMENT TRANSITION DYNAMICS]")
    print(f" Total Compared Frames : {ref_analysis['total_compared']}")
    print(f" Corrected Errors (Fixed)   : {len(ref_analysis['corrected'])} frames (Pass 1 Wrong -> Pass 2 Right)")
    print(f" Regressed Errors (Damaged)  : {len(ref_analysis['regressed'])} frames (Pass 1 Right -> Pass 2 Wrong)")
    print(f" Net Correction Gain         : +{ref_analysis['net_correction_delta']} frames")

    if ref_analysis['corrected']:
        print("\n -> Sample Corrected Frames:")
        for item in ref_analysis['corrected'][:3]:
            print(f"    * {item['frame']}: Pass 1 '{item['pass1']}' -> Pass 2 '{item['pass2']}' (GT: {item['gt']})")

    if ref_analysis['regressed']:
        print("\n -> Sample Regressed Frames:")
        for item in ref_analysis['regressed'][:3]:
            print(f"    * {item['frame']}: Pass 1 '{item['pass1']}' -> Pass 2 '{item['pass2']}' (GT: {item['gt']})")

    print("\n[PER-CLASS F1 BREAKDOWN]")
    print(f"{'CLASS':<15} | {'PASS 1 F1':<10} | {'PASS 2 F1':<10} | {'DELTA (Δ)'}")
    print("-" * 55)
    for cls in ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]:
        f1_c1 = met1.get(cls, {}).get("f1-score", 0.0)
        f1_c2 = met2.get(cls, {}).get("f1-score", 0.0)
        print(f"{cls:<15} | {f1_c1:<10.4f} | {f1_c2:<10.4f} | {f1_c2 - f1_c1:+.4f}")

    print("=" * 90 + "\n")


def main():
    args = parse_args()

    if args.run:
        met, preds = load_run_data(args.run)
        ref_analysis = analyze_single_run(preds)
        met1 = compute_metrics_dict(ref_analysis["pass1_records"])
        met2 = met
        print_comparison_report(f"{args.run} (Pass 1)", met1, f"{args.run} (Pass 2)", met2, ref_analysis, as_md=args.md)
    elif args.run1 and args.run2:
        met1, preds1 = load_run_data(args.run1)
        met2, preds2 = load_run_data(args.run2)
        ref_analysis = analyze_two_runs(preds1, preds2)
        print_comparison_report(args.run1, met1, args.run2, met2, ref_analysis, as_md=args.md)
    else:
        print("Error: Specify either --run <dir> for single 2-pass run analysis or --run1 <dir> --run2 <dir> for two-run comparison.")
        sys.exit(1)


if __name__ == "__main__":
    main()
