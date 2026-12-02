"""
scripts/search_runs.py

Search engine for experiment runs in the runs/ directory.

Usage Examples:
  # Search by model name
  python scripts/search_runs.py "model: gemma4:e4b"
  python scripts/search_runs.py "model: qwen3.5"

  # Search with metric thresholds
  python scripts/search_runs.py "acc > 0.48"
  python scripts/search_runs.py "f1 >= 0.45 yolo: true"

  # Combine model, provider, and performance filters
  python scripts/search_runs.py "llm: ollama model: qwen acc > 0.45"

  # View detailed breakdown of a specific run
  python scripts/search_runs.py -d run_20260717_1635

  # Export results as markdown table
  python scripts/search_runs.py "yolo: true" --md
"""

import os
import sys
import glob
import yaml
import json
import re
import argparse
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search Engine for Experiment Runs in the runs/ directory."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Search query string (e.g. 'model: gemma4:e4b', 'acc > 0.5', 'llm: ollama yolo: true')"
    )
    parser.add_argument(
        "-r", "--runs-dir",
        type=str,
        default="runs",
        help="Directory containing run results (default: 'runs')"
    )
    parser.add_argument(
        "-s", "--sort",
        type=str,
        default="accuracy",
        choices=["accuracy", "acc", "f1", "latency", "date", "model", "errors"],
        help="Field to sort results by (default: 'accuracy')"
    )
    parser.add_argument(
        "-o", "--order",
        type=str,
        default="desc",
        choices=["desc", "asc"],
        help="Sort direction (default: 'desc')"
    )
    parser.add_argument(
        "-n", "--limit",
        type=int,
        default=20,
        help="Maximum number of runs to display (default: 20, 0 for all)"
    )
    parser.add_argument(
        "-d", "--details",
        type=str,
        help="Inspect detailed breakdown of a specific run ID (e.g. 'run_20260717_1635')"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output matching runs as raw JSON"
    )
    parser.add_argument(
        "--md", "--markdown",
        action="store_true",
        help="Output matching runs as a GitHub Markdown table"
    )
    return parser.parse_args()


def load_run_data(run_dir: str) -> Optional[Dict[str, Any]]:
    """Loads config, metrics, and summary data for a single run directory."""
    run_id = os.path.basename(run_dir)
    cfg_path = os.path.join(run_dir, "config_backup.yaml")
    met_path = os.path.join(run_dir, "metrics.txt")
    pred_path = os.path.join(run_dir, "predictions.json")

    config = {}
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
        except Exception:
            pass

    metrics = {}
    if os.path.exists(met_path):
        try:
            with open(met_path, 'r', encoding='utf-8') as f:
                metrics = json.load(f) or {}
        except Exception:
            pass

    # Extract key fields
    active_llm = config.get("system", {}).get("active_llm", "unknown")
    llm_cfg = config.get("llm", {}).get(active_llm, {})
    model_name = llm_cfg.get("model_name") or llm_cfg.get("model_path") or "unknown"
    model_name = os.path.basename(str(model_name))

    yolo_cfg = config.get("yolo", {})
    yolo_enabled = bool(yolo_cfg.get("enabled", False))

    prep_cfg = config.get("preprocessing", {})
    include_raw = bool(prep_cfg.get("include_raw", True))
    include_saliency = bool(prep_cfg.get("include_saliency", False))
    include_cropped = bool(prep_cfg.get("include_cropped", False))
    stitch_frames = bool(prep_cfg.get("stitch_frames", False))

    accuracy = float(metrics.get("raw_accuracy", metrics.get("accuracy", 0.0)))
    valid_accuracy = float(metrics.get("valid_accuracy", metrics.get("accuracy", 0.0)))
    weighted_f1 = float(metrics.get("weighted avg", {}).get("f1-score", 0.0))
    macro_f1 = float(metrics.get("macro avg", {}).get("f1-score", 0.0))
    error_count = int(metrics.get("error_count", 0))
    error_rate = float(metrics.get("error_rate", 0.0))
    total_samples = int(metrics.get("total_samples", metrics.get("weighted avg", {}).get("support", 0)))
    avg_latency = float(metrics.get("average_latency_ms", 0.0))

    prompt_path = config.get("paths", {}).get("base_prompt", "")
    prompt_name = os.path.basename(prompt_path) if prompt_path else ""

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "active_llm": active_llm,
        "model_name": model_name,
        "yolo_enabled": yolo_enabled,
        "include_raw": include_raw,
        "include_saliency": include_saliency,
        "include_cropped": include_cropped,
        "stitch_frames": stitch_frames,
        "prompt_name": prompt_name,
        "accuracy": accuracy,
        "valid_accuracy": valid_accuracy,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "error_count": error_count,
        "error_rate": error_rate,
        "total_samples": total_samples,
        "avg_latency": avg_latency,
        "config": config,
        "metrics": metrics,
        "has_predictions": os.path.exists(pred_path)
    }


def parse_query_filters(raw_query: str):
    """
    Parses key:value, metric comparisons (acc>0.5, f1>=0.6), and free text terms.
    """
    # Key-value pattern (e.g. model: gemma4:e4b or llm:ollama or yolo:true)
    kv_pattern = re.compile(r'([a-zA-Z_]+)\s*[:=]\s*(?:"([^"]+)"|\'([^\']+)\'|(\S+))')
    # Comparison pattern (e.g. acc > 0.5, f1 >= 0.4, latency < 2000)
    cmp_pattern = re.compile(r'([a-zA-Z_]+)\s*(>=|<=|>|<|==|=)\s*([0-9]+(?:\.[0-9]+)?)')

    kv_filters = {}
    cmp_filters = []
    
    query_work = raw_query

    for match in cmp_pattern.finditer(raw_query):
        key = match.group(1).lower()
        op = match.group(2)
        val = float(match.group(3))
        cmp_filters.append((key, op, val))
        query_work = query_work.replace(match.group(0), " ")

    for match in kv_pattern.finditer(query_work):
        key = match.group(1).lower()
        val = (match.group(2) or match.group(3) or match.group(4)).strip()
        kv_filters[key] = val
        query_work = query_work.replace(match.group(0), " ")

    free_terms = [t.strip().lower() for t in query_work.split() if t.strip()]

    return kv_filters, cmp_filters, free_terms


def matches_run(run: Dict[str, Any], kv_filters: Dict[str, str], cmp_filters: List[tuple], free_terms: List[str]) -> bool:
    """Checks if a run matches all parsed filters."""

    # 1. Key-Value filters
    for k, v in kv_filters.items():
        v_lower = v.lower()
        if k in ("model", "model_name"):
            if v_lower not in run["model_name"].lower():
                return False
        elif k in ("llm", "active_llm", "provider"):
            if v_lower not in run["active_llm"].lower():
                return False
        elif k in ("yolo", "yolo_enabled"):
            target_bool = v_lower in ("true", "1", "yes", "on")
            if run["yolo_enabled"] != target_bool:
                return False
        elif k in ("stitch", "stitch_frames"):
            target_bool = v_lower in ("true", "1", "yes", "on")
            if run["stitch_frames"] != target_bool:
                return False
        elif k in ("saliency", "include_saliency"):
            target_bool = v_lower in ("true", "1", "yes", "on")
            if run["include_saliency"] != target_bool:
                return False
        elif k in ("cropped", "include_cropped"):
            target_bool = v_lower in ("true", "1", "yes", "on")
            if run["include_cropped"] != target_bool:
                return False
        elif k in ("prompt", "base_prompt"):
            if v_lower not in run["prompt_name"].lower():
                return False
        elif k in ("run", "run_id", "date"):
            if v_lower not in run["run_id"].lower():
                return False

    # 2. Metric Comparison filters
    metric_map = {
        "acc": "accuracy",
        "accuracy": "accuracy",
        "valid_acc": "valid_accuracy",
        "f1": "weighted_f1",
        "weighted_f1": "weighted_f1",
        "macro_f1": "macro_f1",
        "latency": "avg_latency",
        "avg_latency": "avg_latency",
        "errors": "error_count",
        "error_count": "error_count",
        "error_rate": "error_rate",
        "samples": "total_samples"
    }

    for key, op, val in cmp_filters:
        target_metric = metric_map.get(key)
        if not target_metric:
            continue
        actual_val = run.get(target_metric, 0.0)

        if op == ">" and not (actual_val > val):
            return False
        elif op == ">=" and not (actual_val >= val):
            return False
        elif op == "<" and not (actual_val < val):
            return False
        elif op == "<=" and not (actual_val <= val):
            return False
        elif op in ("==", "=") and not (abs(actual_val - val) < 1e-5):
            return False

    # 3. Free text terms (searches serialized run info)
    if free_terms:
        searchable_text = f"{run['run_id']} {run['active_llm']} {run['model_name']} {json.dumps(run['config'])} {json.dumps(run['metrics'])}".lower()
        for term in free_terms:
            if term not in searchable_text:
                return False

    return True


def sort_runs(runs: List[Dict[str, Any]], sort_key: str, order: str) -> List[Dict[str, Any]]:
    key_map = {
        "accuracy": "accuracy",
        "acc": "accuracy",
        "f1": "weighted_f1",
        "latency": "avg_latency",
        "date": "run_id",
        "model": "model_name",
        "errors": "error_count"
    }
    field = key_map.get(sort_key, "accuracy")
    reverse = (order == "desc")
    return sorted(runs, key=lambda r: r.get(field, 0), reverse=reverse)


def display_table_view(runs: List[Dict[str, Any]], total_found: int, query_str: str):
    print("\n" + "=" * 110)
    print(f" EXPERIMENT RUN SEARCH RESULTS | Query: '{query_str if query_str else 'ALL'}'")
    print(f" Found {total_found} matching run(s) | Displaying {len(runs)}")
    print("=" * 110)
    
    header = f"{'RUN ID':<19} | {'LLM':<10} | {'MODEL NAME':<23} | {'YOLO':<5} | {'PREP':<7} | {'ACC':<6} | {'F1':<6} | {'LATENCY':<8} | {'ERR'}"
    print(header)
    print("-" * 110)

    for r in runs:
        prep_str = []
        if r["stitch_frames"]: prep_str.append("Stitch")
        elif r["include_saliency"]: prep_str.append("Sal")
        elif r["include_cropped"]: prep_str.append("Crop")
        else: prep_str.append("Raw")
        prep_disp = ",".join(prep_str)

        yolo_disp = "YES" if r["yolo_enabled"] else "NO"
        acc_disp = f"{r['accuracy']:.4f}" if r['accuracy'] > 0 else "N/A"
        f1_disp = f"{r['weighted_f1']:.4f}" if r['weighted_f1'] > 0 else "N/A"
        lat_disp = f"{r['avg_latency']:.0f}ms" if r['avg_latency'] > 0 else "N/A"
        err_disp = f"{r['error_count']}"

        print(f"{r['run_id']:<19} | {r['active_llm']:<10} | {r['model_name'][:23]:<23} | {yolo_disp:<5} | {prep_disp:<7} | {acc_disp:<6} | {f1_disp:<6} | {lat_disp:<8} | {err_disp}")

    print("=" * 110 + "\n")


def display_markdown_table(runs: List[Dict[str, Any]]):
    print("| Run ID | Active LLM | Model Name | YOLO | Preprocessing | Accuracy | Weighted F1 | Avg Latency | Errors |")
    print("|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in runs:
        prep_str = []
        if r["stitch_frames"]: prep_str.append("Stitch")
        elif r["include_saliency"]: prep_str.append("Saliency")
        elif r["include_cropped"]: prep_str.append("Crop")
        else: prep_str.append("Raw")
        prep_disp = ",".join(prep_str)

        yolo_disp = "Yes" if r["yolo_enabled"] else "No"
        acc_disp = f"{r['accuracy']:.4f}" if r['accuracy'] > 0 else "N/A"
        f1_disp = f"{r['weighted_f1']:.4f}" if r['weighted_f1'] > 0 else "N/A"
        lat_disp = f"{r['avg_latency']:.0f} ms" if r['avg_latency'] > 0 else "N/A"

        print(f"| `{r['run_id']}` | `{r['active_llm']}` | `{r['model_name']}` | {yolo_disp} | {prep_disp} | **{acc_disp}** | **{f1_disp}** | {lat_disp} | {r['error_count']} |")


def display_run_details(run: Dict[str, Any]):
    print("\n" + "=" * 85)
    print(f" DETAILED RUN INSPECTOR: {run['run_id']}")
    print(f" Directory: {run['run_dir']}")
    print("=" * 85)

    print("\n[CONFIGURATION]")
    print(f" Active LLM     : {run['active_llm']}")
    print(f" Model Name     : {run['model_name']}")
    print(f" YOLO Enabled   : {run['yolo_enabled']}")
    print(f" Preprocessing  : Raw={run['include_raw']}, Saliency={run['include_saliency']}, Crop={run['include_cropped']}, Stitch={run['stitch_frames']}")
    print(f" Base Prompt    : {run['prompt_name']}")

    print("\n[PERFORMANCE METRICS]")
    print(f" Raw Accuracy   : {run['accuracy']:.4f} ({run['accuracy']*100:.2f}%)")
    print(f" Valid Accuracy : {run['valid_accuracy']:.4f}")
    print(f" Weighted F1    : {run['weighted_f1']:.4f}")
    print(f" Macro F1       : {run['macro_f1']:.4f}")
    print(f" Total Samples  : {run['total_samples']}")
    print(f" Error Count    : {run['error_count']} (Error Rate: {run['error_rate']*100:.2f}%)")
    print(f" Avg Latency    : {run['avg_latency']:.2f} ms ({run['avg_latency']/1000:.3f} s)")

    metrics = run.get("metrics", {})
    base_classes = ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]
    print("\n[PER-CLASS BREAKDOWN]")
    print(f"{'CLASS':<15} | {'PRECISION':<10} | {'RECALL':<10} | {'F1-SCORE':<10} | {'SUPPORT'}")
    print("-" * 60)
    for cls in base_classes:
        if cls in metrics:
            c_info = metrics[cls]
            prec = f"{c_info.get('precision', 0):.4f}"
            rec = f"{c_info.get('recall', 0):.4f}"
            f1 = f"{c_info.get('f1-score', 0):.4f}"
            sup = f"{int(c_info.get('support', 0))}"
            print(f"{cls:<15} | {prec:<10} | {rec:<10} | {f1:<10} | {sup}")

    print("=" * 85 + "\n")


def main():
    args = parse_args()

    raw_query = " ".join(args.query).strip()

    # Search for runs
    run_paths = sorted(glob.glob(os.path.join(args.runs_dir, "run_*")))
    if not run_paths:
        print(f"Error: No run directories found in '{args.runs_dir}'.")
        sys.exit(1)

    all_runs = []
    for rp in run_paths:
        r_data = load_run_data(rp)
        if r_data:
            all_runs.append(r_data)

    # Detailed inspection mode if requested
    if args.details:
        target_id = args.details.strip()
        matched = [r for r in all_runs if target_id.lower() in r["run_id"].lower()]
        if matched:
            display_run_details(matched[0])
        else:
            print(f"Error: Run '{target_id}' not found in '{args.runs_dir}'.")
        sys.exit(0)

    # Parse query filters
    kv_filters, cmp_filters, free_terms = parse_query_filters(raw_query)

    # Filter runs
    matching_runs = [r for r in all_runs if matches_run(r, kv_filters, cmp_filters, free_terms)]

    # Sort runs
    sorted_runs = sort_runs(matching_runs, args.sort, args.order)

    # Apply limit
    limited_runs = sorted_runs[:args.limit] if args.limit > 0 else sorted_runs

    # Output formatting
    if args.json:
        clean_runs = [{k: v for k, v in r.items() if k not in ("config", "metrics")} for k in limited_runs]
        print(json.dumps(clean_runs, indent=2))
    elif args.md:
        display_markdown_table(limited_runs)
    else:
        display_table_view(limited_runs, len(matching_runs), raw_query)


if __name__ == "__main__":
    main()
