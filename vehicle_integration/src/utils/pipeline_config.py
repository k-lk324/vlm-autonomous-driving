"""
src/utils/pipeline_config.py

Pipeline configuration management for thesis experimental evaluation.
Provides enums, schemas, and CLI argument parsing for 4 perception pipelines
and 4 environmental scenarios.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict

import yaml


class PipelineMode(str, Enum):
    BASELINE = "baseline"
    CONFIG_A = "config_a"
    CONFIG_B = "config_b"
    PROPOSED = "proposed"


class VlmModel(str, Enum):
    GEMMA = "gemma"
    GEMINI = "gemini"
    NONE = "none"


class Scenario(str, Enum):
    NORMAL = "normal"
    INTERSECTION_DISRUPTION = "intersection_disruption"
    MISSING_ROUNDABOUT_SIGN = "missing_roundabout_sign"
    NIGHT_DRIVING = "night_driving"


@dataclass
class PipelineConfig:
    pipeline_mode: PipelineMode
    vlm_model: VlmModel
    scenario: Scenario
    disable_gps: bool
    disable_side_cameras: bool = True
    vlm_api_url: str | None = None
    telemetry_enabled: bool = True
    telemetry_format: str = "jsonl"
    telemetry_dir: str = "outputs/telemetry"


PIPELINE_ACTIVATION_MAP = {
    "baseline": {"sign_det": "normal", "yoloe_det": "off", "semantic_driving": "off"},
    "1":        {"sign_det": "normal", "yoloe_det": "off", "semantic_driving": "off"},
    "config_a": {"sign_det": "off", "yoloe_det": "normal", "semantic_driving": "off"},
    "2":        {"sign_det": "off", "yoloe_det": "normal", "semantic_driving": "off"},
    "config_b": {"sign_det": "normal", "yoloe_det": "off", "semantic_driving": "normal"},
    "3":        {"sign_det": "normal", "yoloe_det": "off", "semantic_driving": "normal"},
    "proposed": {"sign_det": "off", "yoloe_det": "normal", "semantic_driving": "normal"},
    "4":        {"sign_det": "off", "yoloe_det": "normal", "semantic_driving": "normal"},
}


def get_process_activation_map(mode: PipelineMode | str) -> Dict[str, str]:
    """Returns process state mapping for the specified pipeline mode."""
    mode_key = str(mode.value if isinstance(mode, PipelineMode) else mode).lower()
    return dict(PIPELINE_ACTIVATION_MAP.get(mode_key, PIPELINE_ACTIVATION_MAP["proposed"]))


def apply_pipeline_overrides_to_states(
    states_dict: Dict[str, Any],
    var=None,
    config_dict: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Dynamically overlays PIPELINE configuration settings onto states_dict."""
    if not states_dict or not isinstance(states_dict, dict):
        return states_dict

    mode = "proposed"
    disable_side_cameras = False

    if var is not None:
        mode = var.get_config("mode", "PIPELINE", str) or "proposed"
        disable_side_cameras = bool(var.get_config("disable_side_cameras", "PIPELINE", bool))
    elif config_dict and "PIPELINE" in config_dict:
        pipe = config_dict["PIPELINE"]
        mode = pipe.get("mode", "proposed")
        disable_side_cameras = bool(pipe.get("disable_side_cameras", False))
    else:
        try:
            with open("config/config.yaml") as f:
                pipe = (yaml.safe_load(f) or {}).get("PIPELINE", {})
                mode = pipe.get("mode", "proposed")
                disable_side_cameras = bool(pipe.get("disable_side_cameras", False))
        except Exception:
            pass

    activation_map = get_process_activation_map(mode)

    for mode_cfg in states_dict.values():
        if not isinstance(mode_cfg, dict):
            continue

        mode_cfg.update(activation_map)

        if disable_side_cameras:
            mode_cfg["camera_left"] = "off"
            mode_cfg["camera_right"] = "off"
            for sub_val in mode_cfg.values():
                if isinstance(sub_val, dict):
                    if "camera_left" in sub_val:
                        sub_val["camera_left"] = "off"
                    if "camera_right" in sub_val:
                        sub_val["camera_right"] = "off"

    return states_dict


def build_experiment_arg_parser() -> argparse.ArgumentParser:
    """
    Constructs the CLI argument parser for running pipeline experiments.
    """
    parser = argparse.ArgumentParser(
        description="VROOM Pipeline Configuration & Scenario Runner"
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        choices=["baseline", "config_a", "config_b", "proposed"],
        default="proposed",
        help="Perception & reasoning pipeline mode (default: proposed)",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        choices=["gemma", "gemini", "none"],
        default=None,
        help="VLM model variant for Config B & Proposed (default: gemini)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=[
            "normal",
            "intersection_disruption",
            "missing_roundabout_sign",
            "night_driving",
        ],
        default="normal",
        help="Environmental scenario to simulate (default: normal)",
    )
    parser.add_argument(
        "--disable-gps",
        action="store_true",
        default=False,
        help="Disable GPS and path alerts (simulating Intersection Disruption)",
    )
    parser.add_argument(
        "--disable-side-cameras",
        action="store_true",
        default=True,
        help="Disable left and right side cameras (default: True)",
    )
    parser.add_argument(
        "--vlm-api-url",
        type=str,
        default=None,
        help="HTTP URL for remote VLM inference server (e.g. http://192.168.1.50:8000/predict)",
    )
    parser.add_argument(
        "--telemetry-format",
        type=str,
        choices=["jsonl", "csv", "both"],
        default="jsonl",
        help="Telemetry logging format (default: jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/telemetry",
        help="Directory to save telemetry data and logs",
    )
    return parser


def parse_pipeline_args(args: argparse.Namespace) -> PipelineConfig:
    """
    Parses CLI arguments into a validated PipelineConfig instance.
    """
    mode = PipelineMode(args.pipeline.lower())
    
    if mode in (PipelineMode.BASELINE, PipelineMode.CONFIG_A):
        vlm_model = VlmModel.NONE
    else:
        vlm_model_str = args.vlm_model.lower() if args.vlm_model else "gemini"
        vlm_model = VlmModel(vlm_model_str)

    scenario = Scenario(args.scenario.lower())
    disable_gps = args.disable_gps

    return PipelineConfig(
        pipeline_mode=mode,
        vlm_model=vlm_model,
        scenario=scenario,
        disable_gps=disable_gps,
        disable_side_cameras=args.disable_side_cameras,
        vlm_api_url=args.vlm_api_url,
        telemetry_format=args.telemetry_format,
        telemetry_dir=args.output_dir,
    )
