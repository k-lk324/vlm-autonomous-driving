import csv
from datetime import datetime
import json
import os
from typing import Any, Dict, List, Optional
from tools.tracker.config import CSV_HEADER, VLM_CSV_HEADER
from tools.tracker.terminal import Terminal


class ExperimentTracker:
    """Manages reading and writing trial metrics and granular VLM evaluation logs to CSV."""

    def __init__(self, csv_path: str, vlm_csv_path: str = "experiments/vlm_eval_results.csv"):
        self.csv_path = csv_path
        self.vlm_csv_path = vlm_csv_path
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(vlm_csv_path)), exist_ok=True)

        if not os.path.exists(csv_path):
            with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADER)

        if not os.path.exists(vlm_csv_path):
            with open(vlm_csv_path, mode="w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(VLM_CSV_HEADER)

    def get_runs(self, setup_id: str, scenario: str) -> List[Dict[str, str]]:
        if not os.path.exists(self.csv_path):
            return []
        runs = []
        with open(self.csv_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("setup_id") == str(setup_id) and row.get("scenario") == scenario:
                    runs.append(row)
        return runs

    def get_next_trial_number(self, setup_id: str, scenario: str) -> int:
        runs = self.get_runs(setup_id, scenario)
        max_num = 0
        for r in runs:
            try:
                max_num = max(max_num, int(r.get("trial_number", 0)))
            except ValueError:
                pass
        return max_num + 1

    def append_trial(self, row: List[Any]) -> None:
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def append_vlm_evaluations(self, trial_metadata: Dict[str, Any], evaluated_records: List[Dict[str, Any]]) -> None:
        """Appends fine-grained, row-by-row VLM inference evaluations to experiments/vlm_eval_results.csv."""
        if not evaluated_records:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.vlm_csv_path)), exist_ok=True)
        write_header = not os.path.exists(self.vlm_csv_path)
        with open(self.vlm_csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(VLM_CSV_HEADER)
            for rec in evaluated_records:
                loc = rec.get("location", {})
                row = [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    trial_metadata.get("trial_timestamp", ""),
                    trial_metadata.get("setup_id", ""),
                    trial_metadata.get("setup_name", ""),
                    trial_metadata.get("scenario", ""),
                    rec.get("lighting_condition", "daylight"),
                    trial_metadata.get("trial_number", ""),
                    rec.get("inference_idx", ""),
                    rec.get("timestamp_s", ""),
                    loc.get("x", ""),
                    loc.get("y", ""),
                    loc.get("yaw", ""),
                    rec.get("current_fsm_state", ""),
                    rec.get("predicted_state", ""),
                    rec.get("ground_truth_state", ""),
                    rec.get("zone_id", ""),
                    rec.get("zone_type", ""),
                    rec.get("classification_category", ""),
                    rec.get("classification_verdict", ""),
                    1 if rec.get("is_hallucination") else 0,
                    1 if rec.get("is_missed") else 0,
                    1 if rec.get("is_valid") else 0,
                    rec.get("confidence", ""),
                    json.dumps(rec.get("vlm_reasoning", "")),
                    rec.get("e2e_latency_ms", ""),
                    rec.get("inference_latency_ms", ""),
                    rec.get("explanation", ""),
                ]
                writer.writerow(row)

    def print_summary(self, setup_id: str, scenario: str, target_runs: int = 2) -> None:
        runs = self.get_runs(setup_id, scenario)
        if not runs:
            return

        lighting = "Night/Low-Light" if str(scenario).lower() in ("night_driving", "night") else "Daylight"
        print(f"\n{Terminal.BOLD}--- Recent Trials ({len(runs)} recorded | Scenario: '{scenario}' [{lighting}] | target: {target_runs}) -----------------------------------{Terminal.RESET}")
        print(f" {'Run':<5} {'Duration':<10} {'Interv.':<9} {'MTBI':<10} {'Status':<14} {'State Success':<15} {'VLM Halluc.':<14} {'Latency (ms)':<12}")
        print(f" {Terminal.DIM}------------------------------------------------------------------------------------------------------{Terminal.RESET}")

        mtbi_list = []
        vlm_halluc_list = []
        display_count = max(target_runs, 2)
        for r in runs[-display_count:]:
            is_pass = r.get("completed") == "1"
            if is_pass:
                status = f"{Terminal.GREEN}PASS{Terminal.RESET}"
            else:
                reason = r.get("failure_reason", "Fail")[:10]
                status = f"{Terminal.RED}FAIL ({reason}){Terminal.RESET}"

            try:
                mtbi_val = float(r.get("mtbi_s", 0))
                mtbi_list.append(mtbi_val)
            except ValueError:
                pass

            succ_sc = r.get("successful_state_changes_count", "0")
            tot_exp = r.get("total_expected_state_changes_count") or r.get("total_state_changes_count", "0")
            fsm_rate = r.get("fsm_success_rate")
            if fsm_rate:
                sc_str = f"{succ_sc}/{tot_exp} ({fsm_rate}%)"
            else:
                sc_str = f"{succ_sc}/{tot_exp}"

            vlm_tot = r.get("vlm_total_outputs_count")
            vlm_h = r.get("vlm_hallucination_count")
            vlm_hr = r.get("vlm_hallucination_rate")
            if vlm_tot and int(vlm_tot) > 0:
                vlm_str = f"{vlm_h}/{vlm_tot} ({vlm_hr}%)"
                try:
                    vlm_halluc_list.append(float(vlm_hr))
                except ValueError:
                    pass
            else:
                vlm_str = "-"

            lat = r.get("vlm_mean_e2e_latency_ms") or r.get("yoloe_mean_e2e_latency_ms") or "-"
            print(f" #{r.get('trial_number', '-'):<4} {r.get('duration_s', '0') + 's':<10} {r.get('intervention_count', '0'):<9} {r.get('mtbi_s', '0') + 's':<10} {status:<23} {sc_str:<18} {vlm_str:<14} {lat:<12}")

        total_pass = sum(1 for r in runs if r.get("completed") == "1")
        pass_rate = (total_pass / len(runs)) * 100
        avg_mtbi = sum(mtbi_list) / len(mtbi_list) if mtbi_list else 0.0
        avg_vlm_h = (sum(vlm_halluc_list) / len(vlm_halluc_list)) if vlm_halluc_list else None

        vlm_summary_str = f" | Mean VLM Hallucination: {Terminal.BOLD}{avg_vlm_h:.1f}%{Terminal.RESET}" if avg_vlm_h is not None else ""
        print(f" {Terminal.DIM}------------------------------------------------------------------------------------------------------{Terminal.RESET}")
        print(f" Completion Rate: {Terminal.BOLD}{pass_rate:.1f}%{Terminal.RESET} ({total_pass}/{len(runs)}) | Target: {target_runs} runs | Mean MTBI: {Terminal.BOLD}{avg_mtbi:.2f}s{Terminal.RESET}{vlm_summary_str}\n")
