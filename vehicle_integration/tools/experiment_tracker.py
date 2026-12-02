#!/usr/bin/env python3
"""
Live Vehicle Experiment Tracker for BFMC CLI Entrypoint
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from tools.tracker import (
    SETUPS,
    ExperimentTracker,
    Terminal,
    TrialSampler,
    load_config,
    run_trial,
)


def main() -> None:
    board = os.getenv("BOARD", "RPI").upper()
    default_host = os.getenv(f"REDIS_HOST_{board}") or os.getenv("REDIS_HOST_RPI") or "localhost"
    default_password = os.getenv("REDIS_PASSWORD")

    parser = argparse.ArgumentParser(description="Minimalist Experiment Tracker")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--csv", default="experiments/live_eval_results.csv", help="Path to CSV output")
    parser.add_argument("--target-runs", type=int, default=2, help="Target number of runs per condition (default: 2)")
    parser.add_argument("--redis-host", default=default_host, help="Redis host")
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument("--redis-password", default=default_password, help="Redis password")
    args = parser.parse_args()

    tracker = ExperimentTracker(args.csv)
    sampler = TrialSampler(args.redis_host, args.redis_port, args.redis_password)
    setup_id, scenario = load_config(args.config)
    setup_name = SETUPS.get(setup_id, SETUPS["4"])

    print(f"\n{Terminal.BOLD}VROOM-BFMC Experiment Tracker{Terminal.RESET}")
    redis_status = f"{Terminal.GREEN}Connected{Terminal.RESET}" if sampler.connected else f"{Terminal.DIM}Offline (Skipping){Terminal.RESET}"
    print(f"Config: {setup_name} | Scenario: '{scenario}' | Target Runs: {args.target_runs} | Redis: {redis_status}")

    try:
        while True:
            trial_num = tracker.get_next_trial_number(setup_id, scenario)
            tracker.print_summary(setup_id, scenario, target_runs=args.target_runs)

            print(f"Ready for {Terminal.BOLD}Trial #{trial_num} of {args.target_runs}{Terminal.RESET} -> Press {Terminal.CYAN}[ENTER]{Terminal.RESET} to start, {Terminal.CYAN}[r]{Terminal.RESET} to reload config, {Terminal.CYAN}[q]{Terminal.RESET} to quit: ", end="", flush=True)
            ch = Terminal.get_key()
            print()

            if ch in ("q", "Q", "\x03"):
                print("Exiting.")
                break
            elif ch in ("r", "R"):
                setup_id, scenario = load_config(args.config)
                setup_name = SETUPS.get(setup_id, SETUPS["4"])
                print(f"Reloaded config: {setup_name} | Scenario: '{scenario}'")
                continue

            run_trial(setup_id, setup_name, scenario, trial_num, args.target_runs, tracker, sampler)
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")


if __name__ == "__main__":
    main()
