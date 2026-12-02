"""
src/publish/telemetryProcess.py

Telemetry Worker Process for VROOM-BFMC.
Collects camera frame counts, active object detection bounding boxes, VLM reasoning,
and vehicle odometry/states, asynchronously serializing them via TelemetryLogger.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from src.publish.telemetryLogger import TelemetryLogger, TelemetryRecord
from src.workerProcess import WorkerProcess


class TelemetryProcess(WorkerProcess):
    """
    Periodic worker process that gathers decision-cycle telemetry from Redis
    and writes structured records asynchronously.
    """

    def __init__(self, process_id: str = "telemetry"):
        self.logger_engine: TelemetryLogger | None = None
        self.frame_counter: int = 0
        self.pipeline_config_str: str = "proposed"
        self.vlm_model_str: str = "gemini"
        self.scenario_str: str = "normal"
        self.gps_disabled: bool = False
        self.telemetry_enabled: bool = True
        super().__init__(process_id)

    def init_params(self, from_restart: bool = False) -> None:
        super().init_params(from_restart)
        self.frame_counter = 0

        # Read active experiment configuration from Redis / config
        self.pipeline_config_str = (
            self.var.get_config("mode", "PIPELINE", str) or "proposed"
        ).strip().lower()
        self.vlm_model_str = (
            self.var.get_config("vlm_model", "PIPELINE", str) or "gemini"
        ).strip().lower()
        self.scenario_str = (
            self.var.get_config("scenario", "PIPELINE", str) or "normal"
        ).strip().lower()
        self.gps_disabled = bool(
            self.var.get_config("disable_gps", "PIPELINE", bool) or False
        )

        enabled_cfg = self.var.get_config("enabled", "PIPELINE.telemetry", bool)
        self.telemetry_enabled = True if enabled_cfg is None else bool(enabled_cfg)

        output_dir = self.var.get_config("output_dir", "PIPELINE.telemetry", str) or "outputs/telemetry"
        file_format = self.var.get_config("format", "PIPELINE.telemetry", str) or "jsonl"

        if self.logger_engine is not None:
            self.logger_engine.flush_and_close()
            self.logger_engine = None

        if self.telemetry_enabled:
            self.logger_engine = TelemetryLogger(
                output_dir=output_dir,
                file_format=file_format,
                flush_interval=0.5,
            )
            self.log.info(
                f"TelemetryProcess initialized for {self.pipeline_config_str} (VLM: {self.vlm_model_str}, "
                f"Scenario: {self.scenario_str}, GPS Disabled: {self.gps_disabled}, Format: {file_format}, Dir: {output_dir})"
            )
        else:
            self.log.info("TelemetryProcess is disabled by configuration (PIPELINE.telemetry.enabled=False).")

    def _extract_bounding_boxes(self) -> List[Dict[str, Any]]:
        """
        Extracts active bounding boxes from YOLO (sign_det) or YOLOE (yoloe_det).
        """
        bboxes: List[Dict[str, Any]] = []

        if self.pipeline_config_str in ("config_a", "proposed", "2", "4"):
            yoloe_data = self.var.get_data("output", "yoloe_det") or {}
            raw_dets = yoloe_data.get("detections", []) if isinstance(yoloe_data, dict) else []
            if raw_dets and isinstance(raw_dets, list):
                for det in raw_dets:
                    if isinstance(det, dict):
                        bboxes.append({
                            "class": det.get("class_name", "unknown"),
                            "confidence": round(float(det.get("confidence", 0.0)), 3),
                            "bbox": det.get("bbox_xyxy", det.get("bbox", [])),
                        })
            else:
                # Fallback to sign_det if yoloe_det detections list is not available
                sign_data = self.var.get_data("output", "sign_det") or {}
                items = sign_data.values() if isinstance(sign_data, dict) else (sign_data if isinstance(sign_data, list) else [])
                for item in items:
                    if isinstance(item, dict):
                        bboxes.append({
                            "class": item.get("name", item.get("class_name", "unknown")),
                            "confidence": round(float(item.get("confidence", 0.0)), 3),
                            "bbox": item.get("bbox", item.get("bbox_xyxy", [])),
                        })
        else:
            sign_data = self.var.get_data("output", "sign_det") or {}
            items = sign_data.values() if isinstance(sign_data, dict) else (sign_data if isinstance(sign_data, list) else [])
            for item in items:
                if isinstance(item, dict):
                    bboxes.append({
                        "class": item.get("name", item.get("class_name", "unknown")),
                        "confidence": round(float(item.get("confidence", 0.0)), 3),
                        "bbox": item.get("bbox", item.get("bbox_xyxy", [])),
                    })

        return bboxes

    def main(self) -> None:
        if not self.telemetry_enabled or self.logger_engine is None:
            return

        self.frame_counter += 1

        # 1. Bounding Boxes
        bboxes = self._extract_bounding_boxes()

        # 2. VLM Reasoning Output
        vlm_reasoning_out = None
        if self.pipeline_config_str in ("config_b", "proposed", "3", "4") and self.vlm_model_str not in ("none", "null", ""):
            vlm_data = self.var.get_data("output", "semantic_driving") or {}
            if isinstance(vlm_data, dict) and vlm_data:
                vlm_reasoning_out = {
                    "predicted_state": vlm_data.get("predicted_state") or vlm_data.get("recommended_state"),
                    "recommended_state": vlm_data.get("recommended_state") or vlm_data.get("predicted_state"),
                    "confidence": vlm_data.get("confidence"),
                    "reasoning": vlm_data.get("vlm_reasoning") or vlm_data.get("reasoning_output"),
                    "latency_ms": vlm_data.get("latency_ms") or vlm_data.get("inference_latency_ms"),
                }
            elif vlm_data:
                vlm_reasoning_out = vlm_data

        # 3. Vehicle State Telemetry
        speed_data = self.var.get_data("output", "commanded_speed") or {}
        steer_data = self.var.get_data("output", "commanded_steer") or {}
        desired_speed_data = self.var.get_data("output", "desired_speed") or {}
        encoder_data = self.var.get_data("input", "encoder") or {}
        ekf_pose = self.var.get_data("input", "ekf_pose") or {}
        fsm_data = self.var.get_data("output", "fsm") or {}
        
        states = fsm_data.get("states", []) if isinstance(fsm_data, dict) else []
        current_state = states[-1] if states else "NONE"
        substate_val = "NONE"
        if current_state != "NONE":
            substate_data = self.var.get_data("output", f"substate_{current_state.lower()}") or {}
            if isinstance(substate_data, dict):
                substate_val = substate_data.get("value", "NONE")

        cmd_speed = speed_data.get("value", 0.0) if isinstance(speed_data, dict) else (float(speed_data) if isinstance(speed_data, (int, float)) else 0.0)
        cmd_steer = steer_data.get("value", 0.0) if isinstance(steer_data, dict) else (float(steer_data) if isinstance(steer_data, (int, float)) else 0.0)
        desired_speed = desired_speed_data.get("value", 0.0) if isinstance(desired_speed_data, dict) else (float(desired_speed_data) if isinstance(desired_speed_data, (int, float)) else 0.0)
        enc_speed = encoder_data.get("speed", 0.0) if isinstance(encoder_data, dict) else (float(encoder_data) if isinstance(encoder_data, (int, float)) else 0.0)

        vehicle_telemetry = {
            "speed": cmd_speed,
            "steer": cmd_steer,
            "desired_speed": desired_speed,
            "encoder_speed": enc_speed,
            "fsm_state": current_state,
            "fsm_substate": substate_val,
            "ekf_pose": ekf_pose if isinstance(ekf_pose, dict) else {},
        }

        record = TelemetryRecord(
            camera_frame_id=self.frame_counter,
            pipeline_config=self.pipeline_config_str,
            vlm_model=self.vlm_model_str,
            scenario=self.scenario_str,
            gps_disabled=self.gps_disabled,
            object_detection_bounding_boxes=bboxes,
            vlm_reasoning_output=vlm_reasoning_out,
            vehicle_telemetry=vehicle_telemetry,
        )

        self.logger_engine.log_record(record)

    def stop(self, yet_run: bool = False) -> None:
        try:
            super().stop(yet_run)
        except Exception:
            pass
        if self.logger_engine is not None:
            self.logger_engine.flush_and_close()


if __name__ == "__main__":
    proc = TelemetryProcess("telemetry")
    proc.start()
