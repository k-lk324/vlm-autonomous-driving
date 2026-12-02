"""Trial execution loop: live keystroke handling, intervention classification, and transition review."""

import json
import sys
import time
from datetime import datetime
from typing import Any, Dict, List
from tools.tracker.config import (
    FAIL_REASONS,
    INTERVENTION_CAUSES,
    MISSED_STATE_TYPES,
    TRANSITION_ERROR_REASONS,
)
from tools.tracker.map_visualizer import draw_state_changes_on_map
from tools.tracker.sampler import TrialSampler
from tools.tracker.storage import ExperimentTracker
from tools.tracker.terminal import Terminal


def run_trial(
    setup_id: str,
    setup_name: str,
    scenario: str,
    trial_num: int,
    target_runs: int,
    tracker: ExperimentTracker,
    sampler: TrialSampler,
) -> None:
    """Executes a single interactive trial run with keyboard polling."""
    print(f"\n{Terminal.CYAN}{Terminal.BOLD}[TRIAL #{trial_num} of {target_runs}]{Terminal.RESET} | {setup_name} | Scenario: {Terminal.BOLD}{scenario}{Terminal.RESET}")
    print(f"{Terminal.DIM}Controls: [SPACE/i] Intervene | [c/ENTER] Complete | [f] Fail | [q] Discard{Terminal.RESET}")

    start_time = time.time()
    interventions: List[float] = []
    sampler.start(start_time)
    status = None
    fail_reason = ""

    try:
        while True:
            elapsed = time.time() - start_time
            count = len(interventions)
            curr_mtbi = (elapsed / count) if count > 0 else elapsed

            mins, secs = divmod(int(elapsed), 60)
            timer_str = f"{mins:02d}:{secs:02d}.{int((elapsed % 1) * 10)}"
            state_count = len(sampler.get_state_changes())
            sys.stdout.write(
                f"{Terminal.CLEAR_LINE}Time: {timer_str} | Interventions: {Terminal.BOLD}{count}{Terminal.RESET} | State Transitions: {Terminal.BOLD}{state_count}{Terminal.RESET} | MTBI: {curr_mtbi:.1f}s "
            )
            sys.stdout.flush()

            key = Terminal.get_key_timeout(0.1)
            if not key:
                continue

            if key in (" ", "i", "I"):
                interventions.append(round(elapsed, 2))
            elif key in ("c", "C", "\r", "\n"):
                status = "PASS"
                break
            elif key in ("f", "F"):
                status = "FAIL"
                break
            elif key in ("q", "Q", "\x03"):  # q or Ctrl+C
                status = "CANCEL"
                break
    finally:
        sampler.stop()
        sys.stdout.write(f"{Terminal.CLEAR_LINE}")
        sys.stdout.flush()

    duration = round(time.time() - start_time, 2)

    if status == "CANCEL":
        print(f"{Terminal.YELLOW}[WARNING] Trial #{trial_num} discarded.{Terminal.RESET}")
        return

    # Sampled transition and trajectory data
    detected_state_changes = sampler.get_state_changes()
    trajectory = sampler.get_trajectory()
    total_detected_count = len(detected_state_changes)

    # Enrich interventions with active FSM state and location context
    intervention_contexts: List[Dict[str, Any]] = []
    for idx, ts in enumerate(interventions, start=1):
        # Determine active state at timestamp ts
        active_st = "lane_keeping (initial)"
        last_trans_ts = 0.0
        for sc in detected_state_changes:
            if sc.get("timestamp_s", 0.0) <= ts:
                active_st = sc.get("to_state", "unknown")
                last_trans_ts = sc.get("timestamp_s", 0.0)
            else:
                break

        # Find closest vehicle coordinates at timestamp ts
        int_loc = {}
        if trajectory:
            closest_pt = min(trajectory, key=lambda p: abs(p.get("t", 0.0) - ts))
            if abs(closest_pt.get("t", 0.0) - ts) <= 2.0:
                int_loc = {"x": closest_pt["x"], "y": closest_pt["y"]}

        intervention_contexts.append({
            "idx": idx,
            "timestamp_s": ts,
            "active_state": active_st,
            "last_transition_ts": last_trans_ts,
            "location": int_loc,
        })

    # Render initial preview map with trajectory, transition pins, and intervention markers
    try:
        preview_map = draw_state_changes_on_map(
            detected_state_changes,
            setup_id,
            scenario,
            trial_num,
            trajectory=trajectory,
            interventions=intervention_contexts,
        )
    except Exception as e:
        preview_map = None

    # Print complete Trial Timeline FIRST so tester has full context
    print(f"\n{Terminal.CYAN}{Terminal.BOLD}--- Trial #{trial_num} Timeline & Transitions -----------------------------------{Terminal.RESET}")
    print(f" {'Time':<8} {'Event / Type':<32} {'Location':<18} {'Context'}")
    print(f" {Terminal.DIM}------------------------------------------------------------------------------{Terminal.RESET}")

    # Build chronological timeline of transitions and interventions
    timeline_events = []
    for idx, sc in enumerate(detected_state_changes, start=1):
        timeline_events.append({
            "t": sc.get("timestamp_s", 0.0),
            "kind": "trans",
            "idx": idx,
            "data": sc,
        })
    for icontext in intervention_contexts:
        timeline_events.append({
            "t": icontext["timestamp_s"],
            "kind": "interv",
            "idx": icontext["idx"],
            "data": icontext,
        })
    timeline_events.sort(key=lambda e: e["t"])

    if not timeline_events:
        print(f" {Terminal.DIM}No state transitions or interventions recorded.{Terminal.RESET}")
    else:
        for ev in timeline_events:
            t_str = f"{ev['t']:.1f}s"
            if ev["kind"] == "trans":
                sc = ev["data"]
                label = f"[Marker #{ev['idx']}] {sc.get('from_state', '?')} -> {sc.get('to_state', '?')}"
                loc = sc.get("location", {})
                loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "-"
                print(f" {t_str:<8} {label:<32} {loc_str:<18} {Terminal.CYAN}State Transition{Terminal.RESET}")
            else:
                it = ev["data"]
                label = f"[Int #{ev['idx']}] Active: {it['active_state']}"
                loc = it.get("location", {})
                loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "-"
                print(f" {t_str:<8} {label:<32} {loc_str:<18} {Terminal.YELLOW}Intervention Point [I{ev['idx']}]{Terminal.RESET}")

    print(f" {Terminal.DIM}------------------------------------------------------------------------------{Terminal.RESET}")
    if preview_map:
        print(f" {Terminal.CYAN}[MAP PREVIEW]{Terminal.RESET} Saved to: {Terminal.BOLD}{preview_map}{Terminal.RESET}")

    if status == "FAIL":
        print(f"\n{Terminal.RED}Trial Failed.{Terminal.RESET} Select reason: [1] Collision  [2] Out of Bounds  [3] Timeout  [4] Other")
        choice = Terminal.get_key()
        fail_reason = FAIL_REASONS.get(choice, "Terminal Failure")

    # Prompt user for intervention causes with full transition and location context
    intervention_causes: List[str] = []
    intervention_details: List[Dict[str, Any]] = []
    if intervention_contexts:
        print(f"\n{Terminal.CYAN}{Terminal.BOLD}Intervention Cause Classification ({len(intervention_contexts)} recorded):{Terminal.RESET}")
        for it in intervention_contexts:
            idx = it["idx"]
            ts = it["timestamp_s"]
            active_st = it["active_state"]
            loc = it.get("location", {})
            loc_str = f" @ (x={loc['x']:.2f}m, y={loc['y']:.2f}m)" if loc and "x" in loc and "y" in loc else ""
            print(f" Intervention #{idx} at {ts}s{loc_str}:")
            print(f"   {Terminal.DIM}Active FSM State: '{active_st}' (transitioned at {it['last_transition_ts']:.1f}s){Terminal.RESET}")
            print("   [1] Stuck  [2] Wrong FSM State  [3] Collision  [4] Maneuver Fail  [5] Lane Departure  [6] Other")
            print("   Select cause [1-6, default: 1]: ", end="", flush=True)
            choice = Terminal.get_key()
            print(f"[{choice}]")
            cause = INTERVENTION_CAUSES.get(choice, INTERVENTION_CAUSES["1"])
            it["cause"] = cause
            intervention_causes.append(cause)
            intervention_details.append({"timestamp_s": ts, "cause": cause, "active_state": active_st, "location": loc})

    # Human evaluation of detected state transitions
    evaluated_state_changes: List[Dict[str, Any]] = []
    if detected_state_changes:
        print(f"\n{Terminal.CYAN}{Terminal.BOLD}Detected State Transitions Review ({total_detected_count} detected):{Terminal.RESET}")
        for idx, sc in enumerate(detected_state_changes):
            loc_data = sc.get("location", {})
            loc_str = ""
            if loc_data and "x" in loc_data and "y" in loc_data:
                loc_str = f" @ (x={loc_data['x']:.2f}m, y={loc_data['y']:.2f}m)"
            trans_label = f"{sc['from_state']} -> {sc['to_state']} (at {sc['timestamp_s']}s{loc_str})"
            print(f" [Marker #{idx + 1}] Transition: {trans_label}")
            print("   Was this state change correct/successful? [y/n, default: y]: ", end="", flush=True)
            choice = Terminal.get_key()
            print(f"[{choice}]")
            is_success = choice.lower() not in ("n", "0", "f")

            err_reason = ""
            if not is_success:
                print("   Select error issue: [1] Spurious/Unexpected  [2] Wrong State Entered  [3] Poor Timing  [4] Other")
                print("   Choice [1-4, default: 1]: ", end="", flush=True)
                err_choice = Terminal.get_key()
                err_reason = TRANSITION_ERROR_REASONS.get(err_choice, TRANSITION_ERROR_REASONS["1"])
                print(f"[{err_choice}] ({err_reason})")

            sc_record = dict(sc)
            sc_record["user_verified_success"] = is_success
            if not is_success:
                sc_record["error_reason"] = err_reason
            evaluated_state_changes.append(sc_record)


    # Human evaluation of missed state transitions (False Negatives)
    missed_state_changes: List[Dict[str, Any]] = []
    print(f"\n{Terminal.CYAN}{Terminal.BOLD}Missed State Transitions Evaluation:{Terminal.RESET}")
    print(" Were there any MISSED state transitions that the car failed to trigger? [0-9, default: 0]: ", end="", flush=True)
    choice = Terminal.get_key()
    print(f"[{choice}]")
    missed_count = int(choice) if choice.isdigit() else 0

    for m_idx in range(missed_count):
        print(f" Missed Event #{m_idx + 1}:")
        print("   [1] Intersection  [2] Roundabout  [3] Parking  [4] Other")
        print("   Select missed feature [1-4, default: 1]: ", end="", flush=True)
        m_choice = Terminal.get_key()
        print(f"[{m_choice}]")
        m_state = MISSED_STATE_TYPES.get(m_choice, MISSED_STATE_TYPES["1"])
        missed_state_changes.append({"missed_state": m_state})

    successful_state_changes_count = sum(
        1 for sc in evaluated_state_changes if sc.get("user_verified_success", False)
    )
    spurious_state_changes_count = sum(
        1 for sc in evaluated_state_changes if not sc.get("user_verified_success", False)
    )
    missed_state_changes_count = len(missed_state_changes)
    total_expected_state_changes_count = successful_state_changes_count + missed_state_changes_count

    total_evaluated = successful_state_changes_count + spurious_state_changes_count + missed_state_changes_count
    fsm_success_rate = (
        round((successful_state_changes_count / total_evaluated) * 100, 1)
        if total_evaluated > 0
        else 100.0
    )

    count = len(interventions)
    mtbi = round(duration / count, 2) if count > 0 else duration
    stats = sampler.get_stats()

    # Zero-human automated VLM evaluation via annotated map coordinates
    from tools.tracker.map_ground_truth import MapGroundTruth
    map_gt = MapGroundTruth()
    vlm_outputs = sampler.get_vlm_outputs()
    vlm_eval_results = map_gt.evaluate_trial(vlm_outputs, scenario=scenario)
    evaluated_vlm_records = vlm_eval_results.get("evaluated_records", [])
    vlm_tot = vlm_eval_results.get("vlm_total_outputs_count", 0)
    vlm_evaluable = vlm_eval_results.get("vlm_evaluable_outputs_count", vlm_tot)
    vlm_unevaluable = vlm_eval_results.get("vlm_unevaluable_count", 0)
    vlm_api_errors = vlm_eval_results.get("vlm_api_error_count", 0)
    vlm_api_error_rate = vlm_eval_results.get("vlm_api_error_rate", 0.0)
    vlm_h = vlm_eval_results.get("vlm_hallucination_count", 0)
    vlm_hr = vlm_eval_results.get("vlm_hallucination_rate", 0.0)
    vlm_missed = vlm_eval_results.get("vlm_missed_count", 0)
    vlm_prec = vlm_eval_results.get("vlm_precision", 100.0)
    vlm_rec = vlm_eval_results.get("vlm_recall", 100.0)
    vlm_f1 = vlm_eval_results.get("vlm_f1_score", 100.0)

    trial_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    row = [
        trial_timestamp,
        setup_id,
        setup_name,
        scenario,
        trial_num,
        duration,
        count,
        json.dumps(interventions),
        json.dumps(intervention_causes),
        json.dumps(intervention_details),
        successful_state_changes_count,
        spurious_state_changes_count,
        missed_state_changes_count,
        total_expected_state_changes_count,
        json.dumps(evaluated_state_changes),
        json.dumps(missed_state_changes),
        fsm_success_rate,
        mtbi,
        1 if status == "PASS" else 0,
        fail_reason,
        stats["vlm_mean_e2e_latency_ms"],
        stats["vlm_mean_infer_latency_ms"],
        stats["yoloe_mean_e2e_latency_ms"],
        stats["yoloe_mean_infer_latency_ms"],
        vlm_tot,
        vlm_h,
        vlm_hr,
        vlm_missed,
        vlm_prec,
        vlm_rec,
        vlm_f1,
        json.dumps(evaluated_vlm_records),
        "",
    ]
    tracker.append_trial(row)

    # Append granular per-inference evaluations to experiments/vlm_eval_results.csv
    if evaluated_vlm_records:
        trial_metadata = {
            "trial_timestamp": trial_timestamp,
            "setup_id": setup_id,
            "setup_name": setup_name,
            "scenario": scenario,
            "trial_number": trial_num,
        }
        tracker.append_vlm_evaluations(trial_metadata, evaluated_vlm_records)

    tag = f"{Terminal.GREEN}[PASS]{Terminal.RESET}" if status == "PASS" else f"{Terminal.RED}[FAIL: {fail_reason}]{Terminal.RESET}"
    print(f"\n{tag} [Trial #{trial_num} of {target_runs}] Time: {duration}s | Interventions: {count} | MTBI: {mtbi}s")
    print(
        f" {Terminal.CYAN}[FSM EVAL]{Terminal.RESET} Correct: {Terminal.BOLD}{successful_state_changes_count}{Terminal.RESET} | "
        f"Spurious: {Terminal.BOLD}{spurious_state_changes_count}{Terminal.RESET} | "
        f"Missed: {Terminal.BOLD}{missed_state_changes_count}{Terminal.RESET} | "
        f"Success Rate: {Terminal.BOLD}{fsm_success_rate:.1f}%{Terminal.RESET} ({successful_state_changes_count}/{total_expected_state_changes_count} expected)"
    )

    if evaluated_vlm_records:
        lighting_tag = "Night/Low-Light" if str(scenario).lower() in ("night_driving", "night") else "Daylight"
        print(f"\n{Terminal.CYAN}{Terminal.BOLD}--- Automated VLM Ground-Truth Evaluation ({vlm_tot} inferences | Scenario: '{scenario}' [{lighting_tag}]) ---{Terminal.RESET}")
        print(f" {'#':<4} {'Time':<8} {'Location':<18} {'Prediction':<16} {'Ground Truth':<16} {'Zone Type':<16} {'Automated Verdict'}")
        print(f" {Terminal.DIM}----------------------------------------------------------------------------------------------------------------{Terminal.RESET}")
        for v in evaluated_vlm_records:
            loc = v.get("location", {})
            loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "-"
            if v.get("classification_category") == "UNEVALUABLE":
                verdict_str = f"{Terminal.YELLOW}[SKIP] {v['classification_verdict']}{Terminal.RESET}"
            elif v.get("is_valid"):
                verdict_str = f"{Terminal.GREEN}[OK] {v['classification_verdict']}{Terminal.RESET}"
            else:
                verdict_str = f"{Terminal.RED}[!] {v['classification_verdict']}{Terminal.RESET}"
            print(f" {v['inference_idx']:<4} {str(round(v['timestamp_s'], 1)) + 's':<8} {loc_str:<18} {v['predicted_state']:<16} {v['ground_truth_state']:<16} {v['zone_type']:<16} {verdict_str}")
        print(f" {Terminal.DIM}----------------------------------------------------------------------------------------------------------------{Terminal.RESET}")
        print(
            f" {Terminal.CYAN}[VLM EVAL]{Terminal.RESET} "
            f" Total: {Terminal.BOLD}{vlm_tot}{Terminal.RESET} | "
            f"Semantic evaluable: {Terminal.BOLD}{vlm_evaluable}{Terminal.RESET} | "
            f"Unevaluable: {Terminal.BOLD}{vlm_unevaluable}{Terminal.RESET} | "
            f"API errors: {Terminal.BOLD}{vlm_api_errors}{Terminal.RESET} "
            f"({vlm_api_error_rate}%) | "
            f"False activations (FP): {Terminal.BOLD}{vlm_h}{Terminal.RESET} "
            f"({vlm_hr}%) | "
            f"Missed (FN): {Terminal.BOLD}{vlm_missed}{Terminal.RESET} | "
            f"Precision: {Terminal.BOLD}{vlm_prec}%{Terminal.RESET} | "
            f"Recall: {Terminal.BOLD}{vlm_rec}%{Terminal.RESET} | "
            f"F1: {Terminal.BOLD}{vlm_f1}%{Terminal.RESET}"
        )

    # Print textual transitions and interventions breakdown table
    if evaluated_state_changes or intervention_contexts or missed_state_changes:
        print(f"\n{Terminal.BOLD}--- Trial #{trial_num} Events & State Transitions Summary -------------------------{Terminal.RESET}")
        print(f" {'#':<4} {'Time':<8} {'Event / State Transition':<34} {'Location':<18} {'Evaluation / Details'}")
        print(f" {Terminal.DIM}--------------------------------------------------------------------------------------{Terminal.RESET}")
        for idx, sc in enumerate(evaluated_state_changes, start=1):
            ts = f"{sc.get('timestamp_s', 0.0):.1f}s"
            trans = f"{sc.get('from_state', '?')} -> {sc.get('to_state', '?')}"
            loc = sc.get("location", {})
            loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "-"
            is_ok = sc.get("user_verified_success", True)
            err = sc.get("error_reason", "")
            eval_str = f"{Terminal.GREEN}[OK] Valid{Terminal.RESET}" if is_ok else f"{Terminal.RED}[X] {err or 'Incorrect'}{Terminal.RESET}"
            print(f" {idx:<4} {ts:<8} {trans:<34} {loc_str:<18} {eval_str}")
        for it in intervention_contexts:
            ts = f"{it.get('timestamp_s', 0.0):.1f}s"
            cause = it.get("cause", "Intervention")
            act_st = it.get("active_state", "unknown")
            loc = it.get("location", {})
            loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "-"
            print(f" {'I'+str(it['idx']):<4} {ts:<8} {f'Manual Intervention ({cause})':<34} {loc_str:<18} {Terminal.YELLOW}State: {act_st}{Terminal.RESET}")
        for m_idx, m_sc in enumerate(missed_state_changes, start=1):
            m_state = m_sc.get("missed_state", "Unknown")
            print(f" {'M'+str(m_idx):<4} {'-':<8} {f'[Missed {m_state}]':<34} {'-':<18} {Terminal.YELLOW}[MISSED EVENT]{Terminal.RESET}")
        print(f" {Terminal.DIM}--------------------------------------------------------------------------------------{Terminal.RESET}")

    # Draw final annotated map reflecting human review and missed events
    try:
        final_map_path = draw_state_changes_on_map(
            evaluated_state_changes,
            setup_id,
            scenario,
            trial_num,
            trajectory=trajectory,
            missed_transitions=missed_state_changes,
            interventions=intervention_contexts,
        )
        if final_map_path:
            print(f" {Terminal.CYAN}[MAP]{Terminal.RESET} Final annotated map saved to: {Terminal.BOLD}{final_map_path}{Terminal.RESET}")
    except Exception as e:
        print(f" {Terminal.DIM}[MAP] Note: Could not render final map: {e}{Terminal.RESET}")
