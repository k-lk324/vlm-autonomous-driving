import os
import sys
import subprocess
import argparse
import yaml
import json
import time
import shutil

# Ensure project root is in path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.core.config_schema import AppConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Config Parameter Sweep, Grid Search & Queue Runner")
    parser.add_argument(
        "--param", 
        type=str, 
        help="Nested parameter to vary (e.g. 'llm.ollama.temperature'). Use only with --values."
    )
    parser.add_argument(
        "--values", 
        type=str, 
        help="Comma-separated list of values to sweep (e.g. '0.1,0.5'). Use only with --param."
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml", 
        help="Path to the base config file."
    )
    parser.add_argument(
        "--experiments", "-e",
        type=str,
        help="Path to experiments config YAML file containing 'queue' or 'grid' definitions."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all target configurations using Pydantic schema without executing inference."
    )
    parser.add_argument(
        "runs",
        nargs="*",
        help="Queue of arbitrary parameter changes in the format 'param.path=value' (e.g. 'llm.ollama.temperature=0.5')."
    )
    return parser.parse_args()


def set_nested_value(d, keys, value):
    """Sets a value in a nested dict, casting it properly."""
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    
    target_key = keys[-1]
    if target_key in d:
        orig_val = d[target_key]
        try:
            parsed_val = yaml.safe_load(value)
            if isinstance(orig_val, list) and not isinstance(parsed_val, list):
                parsed_val = [item.strip() for item in str(value).strip('[]').split(',')]
            if isinstance(orig_val, bool) and not isinstance(parsed_val, bool):
                parsed_val = str(value).lower() in ('true', '1', 'yes', 'on')
            if isinstance(orig_val, int) and not isinstance(parsed_val, int):
                parsed_val = int(parsed_val)
            elif isinstance(orig_val, float) and not isinstance(parsed_val, float):
                parsed_val = float(parsed_val)
            d[target_key] = parsed_val
        except Exception:
            d[target_key] = value
    else:
        try:
            d[target_key] = yaml.safe_load(value)
        except Exception:
            d[target_key] = value


def find_latest_run(runs_dir="runs"):
    if not os.path.isdir(runs_dir):
        return None
    subdirs = [os.path.join(runs_dir, d) for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))]
    if not subdirs:
        return None
    return max(subdirs, key=os.path.getmtime)


def run_sweep():
    args = parse_args()
    config_path = os.path.join(project_root, args.config)
    
    if not os.path.isfile(config_path):
        print(f"Error: Base configuration file not found at {config_path}")
        sys.exit(1)

    targets = []
    
    if not args.experiments and not args.param and not args.runs:
        args.experiments = "experiments/experiments.yaml"

    if args.experiments:
        exp_path = os.path.join(project_root, args.experiments)
        if not os.path.isfile(exp_path):
            print(f"Error: Experiments config file not found at {exp_path}")
            sys.exit(1)
        with open(exp_path, 'r') as f:
            exp_data = yaml.safe_load(f) or {}
            
        if 'queue' in exp_data:
            for idx, run in enumerate(exp_data['queue'], 1):
                overrides = run.get('overrides', {})
                results_dir = run.get('results_dir')
                if results_dir:
                    overrides['paths.results_dir'] = results_dir
                name = run.get('name', f"Queue Run {idx}")
                display_parts = [f"{k}={v}" for k, v in overrides.items()]
                targets.append({
                    "name": name,
                    "results_dir": results_dir,
                    "display": f"{name} ({', '.join(display_parts)})",
                    "overrides": overrides
                })
                
        if 'grid' in exp_data:
            grid_dict = exp_data['grid']
            keys = list(grid_dict.keys())
            values = list(grid_dict.values())
            import itertools
            combinations = list(itertools.product(*values))
            for idx, combo in enumerate(combinations, 1):
                overrides = {keys[i]: combo[i] for i in range(len(keys))}
                display_parts = [f"{k}={v}" for k, v in overrides.items()]
                targets.append({
                    "name": f"Grid Run {idx}",
                    "results_dir": None,
                    "display": f"Grid Run {idx} ({', '.join(display_parts)})",
                    "overrides": overrides
                })
    elif args.runs:
        for run_str in args.runs:
            if '=' not in run_str:
                print(f"Error: Invalid run format '{run_str}'. Must be 'param.path=value'.")
                sys.exit(1)
            param_path, val = run_str.split('=', 1)
            targets.append({
                "name": param_path,
                "results_dir": None,
                "display": f"{param_path.strip()} = {val.strip()}",
                "overrides": {param_path.strip(): val.strip()}
            })
    elif args.param and args.values:
        param_path = args.param.strip()
        values = [v.strip() for v in args.values.split(',')]
        for val in values:
            targets.append({
                "name": param_path,
                "results_dir": None,
                "display": f"{param_path} = {val}",
                "overrides": {param_path: val}
            })
    else:
        print("Error: You must specify either an experiments file (-e), a queue of runs, or a sweep with --param and --values.")
        sys.exit(1)

    print(f"Loaded {len(targets)} experiment runs from configuration.")

    # 2. Dry-Run / Validation Pass using Pydantic AppConfig
    print("\n--- Validating Configurations with Pydantic AppConfig ---")
    valid_count = 0
    for idx, target in enumerate(targets, 1):
        try:
            validated_cfg = AppConfig.from_yaml(config_path, overrides=target['overrides'])
            active_llm = validated_cfg.system.active_llm
            print(f"[✓ Valid] Run {idx}/{len(targets)}: {target['name']} -> Active LLM: {active_llm}")
            valid_count += 1
        except Exception as e:
            print(f"[✗ Invalid] Run {idx}/{len(targets)}: {target['name']} -> Validation Error: {e}")

    if args.dry_run:
        print(f"\nDry Run Complete: {valid_count}/{len(targets)} experiment configurations validated successfully.")
        return

    # Backup original config
    backup_path = config_path + ".backup"
    shutil.copy(config_path, backup_path)
    print(f"\nBacked up current config to {os.path.basename(backup_path)}")

    results = []
    
    try:
        for idx, target in enumerate(targets, 1):
            with open(backup_path, 'r') as f:
                cfg = yaml.safe_load(f)
                
            try:
                for param_path, val in target['overrides'].items():
                    set_nested_value(cfg, param_path.split('.'), val)
            except Exception as e:
                print(f"Error setting parameter overrides for {target['display']}: {e}")
                continue
                
            with open(config_path, 'w') as f:
                yaml.dump(cfg, f, default_flow_style=False)
                
            print("\n" + "="*60)
            print(f"RUN {idx}/{len(targets)}: {target['display']}")
            print("="*60)
            
            start_time = time.time()
            
            active_llm = cfg.get("system", {}).get("active_llm", "")
            if active_llm == "yoloe_baseline":
                cmd = [sys.executable, "-m", "src.detectors.yoloe_baseline", "--config", config_path]
                if target['results_dir']:
                    cmd.extend(["--run-dir", target['results_dir']])
            else:
                cmd = [sys.executable, "main.py"]

            process = subprocess.run(cmd, capture_output=True, text=True)
            
            duration = time.time() - start_time
            status = "SUCCESS" if process.returncode == 0 else "FAILED"
            
            latest_run = target['results_dir'] or find_latest_run()
            
            # If main.py was executed and target specified results_dir, copy files over
            if status == "SUCCESS" and target['results_dir'] and active_llm != "yoloe_baseline":
                runs_latest = find_latest_run()
                if runs_latest and os.path.exists(runs_latest) and runs_latest != target['results_dir']:
                    os.makedirs(target['results_dir'], exist_ok=True)
                    for item in os.listdir(runs_latest):
                        s = os.path.join(runs_latest, item)
                        d = os.path.join(target['results_dir'], item)
                        if os.path.isfile(s):
                            shutil.copy2(s, d)

            print(f"Status: {status} | Duration: {duration:.1f}s")
            if process.returncode != 0:
                print(f"Error Output:\n{process.stderr}")
                
            results.append({
                "display": target['display'],
                "status": status,
                "run_dir": latest_run,
                "duration_s": duration
            })
            
    finally:
        if os.path.isfile(backup_path):
            shutil.move(backup_path, config_path)
            print(f"\nRestored original configuration.")
            
    summary_lines = [
        "\n" + "="*105,
        "                                   OFFLINE EXPERIMENTS SUMMARY",
        "="*105,
        f"{'Experiment Setup':<35} | {'Status':<7} | {'Time(s)':<7} | {'Accuracy':<9} | {'Macro F1':<9} | {'ECE':<7} | {'Confidence Diagnosis':<20}",
        "-"*105
    ]
    
    for res in results:
        accuracy = "N/A"
        macro_f1 = "N/A"
        ece = "N/A"
        diagnosis = "N/A"
        
        if res['status'] == "SUCCESS" and res['run_dir']:
            metrics_path = os.path.join(res['run_dir'], "metrics.txt")
            if os.path.isfile(metrics_path):
                try:
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                    
                    acc_val = metrics.get('accuracy')
                    if acc_val is not None:
                        accuracy = f"{acc_val:.2%}"
                    
                    macro_val = metrics.get('macro avg', {}).get('f1-score')
                    if macro_val is not None:
                        macro_f1 = f"{macro_val:.4f}"
                except Exception:
                    pass

            conf_metrics_path = os.path.join(res['run_dir'], "confidence_metrics.txt")
            conf_data = None
            if os.path.isfile(conf_metrics_path):
                try:
                    with open(conf_metrics_path, 'r') as f:
                        conf_file_data = json.load(f)
                        conf_data = conf_file_data.get('confidence_metrics')
                except Exception:
                    pass
            elif os.path.isfile(metrics_path):
                try:
                    with open(metrics_path, 'r') as f:
                        conf_data = json.load(f).get('confidence_metrics')
                except Exception:
                    pass

            if conf_data:
                ece_val = conf_data.get('expected_calibration_error_ece')
                if ece_val is not None:
                    ece = f"{ece_val:.3f}"
                diag_val = conf_data.get('diagnosis')
                if diag_val is not None:
                    diagnosis = str(diag_val)[:20]
                    
        summary_lines.append(f"{res['display'][:35]:<35} | {res['status']:<7} | {res['duration_s']:<7.1f} | {accuracy:<9} | {macro_f1:<9} | {ece:<7} | {diagnosis:<20}")
    summary_lines.append("="*105 + "\n")
    
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    
    os.makedirs(os.path.join(project_root, "results"), exist_ok=True)
    with open(os.path.join(project_root, "results", "offline_experiments_summary.txt"), "w") as f:
        f.write(summary_text)
    print("Saved offline experiments summary report to results/offline_experiments_summary.txt")


if __name__ == "__main__":
    run_sweep()
