"""Configuration constants, mappings, and config loader for experiment tracking."""

import os
from typing import Dict, List, Tuple
import yaml

SETUPS: Dict[str, str] = {
    "1": "Setup 1: Baseline (Classical Lane Keeping + Rules)",
    "2": "Setup 2: Baseline + YOLOE Perception",
    "3": "Setup 3: Baseline + VLM Semantic Driving",
    "4": "Setup 4: Full Pipeline (VLM + YOLOE)",
}

PIPELINE_MODE_TO_SETUP: Dict[str, str] = {
    "baseline": "1",
    "config_a": "2",
    "config_b": "3",
    "proposed": "4",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
}

FAIL_REASONS: Dict[str, str] = {
    "1": "Collision",
    "2": "Out of Bounds",
    "3": "Timeout",
    "4": "Other Failure",
}

INTERVENTION_CAUSES: Dict[str, str] = {
    "1": "Stuck",
    "2": "Wrong FSM State",
    "3": "Collision",
    "4": "Maneuver Fail",
    "5": "Lane Departure",
    "6": "Other",
}

MISSED_STATE_TYPES: Dict[str, str] = {
    "1": "Intersection",
    "2": "Roundabout",
    "3": "Parking",
    "4": "Other",
}

TRANSITION_ERROR_REASONS: Dict[str, str] = {
    "1": "Spurious/Unexpected Trigger",
    "2": "Wrong State Entered",
    "3": "Poor Entry/Exit Timing",
    "4": "Other",
}

CSV_HEADER: List[str] = [
    "timestamp",
    "setup_id",
    "setup_name",
    "scenario",
    "trial_number",
    "duration_s",
    "intervention_count",
    "intervention_timestamps_s",
    "intervention_causes",
    "intervention_details",
    "successful_state_changes_count",
    "spurious_state_changes_count",
    "missed_state_changes_count",
    "total_expected_state_changes_count",
    "evaluated_state_changes",
    "missed_state_changes",
    "fsm_success_rate",
    "mtbi_s",
    "completed",
    "failure_reason",
    "vlm_mean_e2e_latency_ms",
    "vlm_mean_infer_latency_ms",
    "yoloe_mean_e2e_latency_ms",
    "yoloe_mean_infer_latency_ms",
    "vlm_total_outputs_count",
    "vlm_hallucination_count",
    "vlm_hallucination_rate",
    "vlm_missed_count",
    "vlm_precision",
    "vlm_recall",
    "vlm_f1_score",
    "vlm_evaluated_outputs",
    "notes",
]

VLM_CSV_HEADER: List[str] = [
    "timestamp",
    "trial_timestamp",
    "setup_id",
    "setup_name",
    "scenario",
    "lighting_condition",
    "trial_number",
    "inference_idx",
    "timestamp_s",
    "pose_x",
    "pose_y",
    "pose_yaw",
    "current_fsm_state",
    "predicted_state",
    "ground_truth_state",
    "zone_id",
    "zone_type",
    "classification_category",
    "classification_verdict",
    "is_hallucination",
    "is_missed",
    "is_valid",
    "confidence",
    "vlm_reasoning",
    "e2e_latency_ms",
    "inference_latency_ms",
    "explanation",
]


def load_config(config_path: str = "config/config.yaml") -> Tuple[str, str]:
    """Loads setup ID and scenario from YAML config file."""
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
                pipe = cfg.get("PIPELINE", {})
                mode = str(pipe.get("mode", "proposed")).lower()
                scenario = str(pipe.get("scenario", "normal"))
                return PIPELINE_MODE_TO_SETUP.get(mode, "4"), scenario
        except Exception:
            pass
    return "4", "normal"
