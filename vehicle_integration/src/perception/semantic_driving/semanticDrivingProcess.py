"""Semantic Driving Perception Process Module.

This module implements the `SemanticDrivingProcess` worker process, which leverages
Vision-Language Models (VLMs) for high-level scene understanding and semantic state
recommendation (e.g., INTERSECTION, ROUNDABOUT, HIGHWAY, PARKING, LANE_KEEPING).

Supports both:
1. Remote HTTP Inference: Streaming camera frames to a remote VLM server (via THESIS_API_URL).
2. Local Predictor Inference: In-process model execution via `SemanticDrivingPredictor`.

Predictions are temporally debounced across configurable sliding windows and published
to Redis (`output.semantic_driving`) for consumption by the FSM.
"""

from __future__ import annotations

import collections
import datetime as dt
import logging
import os
import time
from typing import Any

import cv2
import numpy as np
import requests

from src.logic.fsm.transitions import FsmStates
from src.workerProcess import WorkerProcess

# Optional local predictor import
try:
    from thesis.semantic_driving import SemanticDrivingPredictor  # type: ignore
    LOCAL_PREDICTOR_AVAILABLE = True
    LOCAL_IMPORT_ERROR: str | None = None
except Exception as err:
    SemanticDrivingPredictor = None
    LOCAL_PREDICTOR_AVAILABLE = False
    LOCAL_IMPORT_ERROR = str(err)


class SemanticDrivingProcess(WorkerProcess):
    """Worker process for VLM-based semantic driving scene understanding.

    Subscribes to front color camera frames, executes remote or local VLM inference,
    computes component latencies, applies temporal debouncing, and publishes state
    recommendations directly to Redis.
    """

    def __init__(self, process_id: str):
        """Initializes the SemanticDrivingProcess instance."""
        self.predictor: Any = None
        self.api_url: str | None = None
        self.file_handler: logging.FileHandler | None = None
        self.run_start_time: float | None = None
        self.log_file_path: str | None = None
        self.debounce_queues: dict[str, collections.deque[tuple[str, float]]] = {}
        self.last_stable_state: str | None = None
        self.vlm_model: str = "gemini"
        self.vlm_max_age_s: float | None = None

        # Rate limiting and HTTP connection management
        self.session: requests.Session | None = None
        self.last_request_time: float = 0.0
        self.request_interval: float = 4.0
        self.request_timeout: float = 5.0
        self.max_image_dim: int = 512
        self.jpeg_quality: int = 80
        self.error_backoff: float = 0.0

        # Request front color camera stream
        req_cam = ({"pos": "front", "sensors": ["color"]},)
        super().__init__(process_id, req_cam=req_cam)

    def _setup_file_logger(self) -> None:
        """Configures a dedicated timestamped log file for semantic driving diagnostics."""
        logs_dir = "logs"
        os.makedirs(logs_dir, exist_ok=True)
        timestamp_str = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file_path = os.path.join(logs_dir, f"semantic_driving_{timestamp_str}.log")

        if self.file_handler is not None:
            self.log.removeHandler(self.file_handler)
            self.file_handler.close()
            self.file_handler = None

        self.file_handler = logging.FileHandler(self.log_file_path)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        self.file_handler.setFormatter(file_formatter)
        self.log.addHandler(self.file_handler)
        self.log.info(f"Dedicated semantic driving log configured: {self.log_file_path}")

    def _init_predictor(self) -> None:
        """Initializes the remote or local prediction engine."""
        self.api_url = (
            self.var.get_config("vlm_api_url", "PIPELINE", str)
            or os.getenv("VLM_API_URL")
            or os.getenv("THESIS_API_URL")
        )

        if self.api_url:
            self.log.info(f"SemanticDriving configured for Remote HTTP Inference: {self.api_url}")
            return

        self.log.info(f"Initializing local SemanticDrivingPredictor (Available: {LOCAL_PREDICTOR_AVAILABLE})")
        if not LOCAL_PREDICTOR_AVAILABLE:
            self.log.warning(f"Local predictor unavailable: {LOCAL_IMPORT_ERROR}")
            return

        if SemanticDrivingPredictor is not None:
            try:
                config_path = os.getenv("THESIS_CONFIG_PATH", "config.yaml")
                self.predictor = SemanticDrivingPredictor(config_path=config_path)
                self.log.info("SemanticDrivingPredictor initialized successfully for local mode.")
            except Exception as exc:
                self.log.error(f"Failed to instantiate local SemanticDrivingPredictor: {exc}")

    def init_params(self, from_restart: bool = False) -> None:
        """Initializes runtime parameters, logging, and model predictor."""
        super().init_params(from_restart)
        self.run_start_time = time.time()
        self.debounce_queues.clear()
        self.last_stable_state = None

        self._setup_file_logger()
        self._init_predictor()

        sec = self.process_id.upper()
        self.request_interval = float(
            self.var.get_config("request_interval", sec, float) or 4.0
        )
        self.request_timeout = float(
            self.var.get_config("request_timeout", sec, float) or 5.0
        )
        self.max_image_dim = int(
            self.var.get_config("max_image_dim", sec, int) or 512
        )
        self.jpeg_quality = int(
            self.var.get_config("jpeg_quality", sec, int) or 80
        )
        self.last_request_time = 0.0
        self.error_backoff = 0.0

        if self.session is not None:
            try:
                self.session.close()
            except Exception:
                pass
        self.session = requests.Session()

        self.vlm_model = (
            self.var.get_config("vlm_model", "PIPELINE", str)
            or os.getenv("VLM_MODEL", "gemini")
        )
        self.vlm_max_age_s = self.var.get_config(
            "vlm_max_age_s", "FSM.HYBRID_CONFIG", float
        )

        # Pre-cache debounce windows for all known FSM states to avoid get_config in main loop
        self.debounce_windows = {}
        for state in FsmStates:
            sec_name = state.value.upper()
            try:
                k = self.var.get_config("llm_debounce_window", f"FSM.{sec_name}", int)
            except Exception:
                k = None
            self.debounce_windows[sec_name] = int(k) if k is not None else 2

    def _get_current_state(self) -> str:
        """Retrieves the active FSM state name, normalized to valid FSM state names."""
        if self.fsm_state:
            return self._normalize_state(str(self.fsm_state))
        fsm_output = self.var.get_data("output", "fsm") or {}
        states = fsm_output.get("states", [])
        if states:
            return self._normalize_state(str(states[-1]))
        return "DEFAULT"

    def _infer_remote(self, color_frame: np.ndarray, start_t: float) -> tuple[str, Any, float | None, float]:
        """Sends frame to remote HTTP VLM inference server.

        Returns:
            Tuple of (predicted_state, reasoning, confidence, inference_latency_ms).
        """
        frame_to_send = color_frame
        if self.max_image_dim > 0:
            h, w = color_frame.shape[:2]
            if max(h, w) > self.max_image_dim:
                scale = self.max_image_dim / float(max(h, w))
                new_w, new_h = int(w * scale), int(h * scale)
                frame_to_send = cv2.resize(color_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)]
        success, encoded_img = cv2.imencode(".jpg", frame_to_send, encode_param)
        if not success:
            raise ValueError("Failed to encode OpenCV color_frame to JPEG")

        files = {"file": ("frame.jpg", encoded_img.tobytes(), "image/jpeg")}
        data = {"model": self.vlm_model}
        
        session = self.session or requests
        response = session.post(self.api_url, files=files, data=data, timeout=self.request_timeout)

        if response.status_code != 200:
            raise RuntimeError(f"HTTP Server error {response.status_code}: {response.text}")

        res_data = response.json()
        predicted_state = (
            res_data.get("recommended_state")
            or res_data.get("predicted_state")
            or "NONE"
        )
        vlm_reasoning = (
            res_data.get("reasoning_output")
            or res_data.get("vlm_reasoning")
            or res_data
        )
        confidence = res_data.get("confidence")
        inference_latency_ms = float(res_data.get("latency_ms", (time.time() - start_t) * 1000.0))

        return str(predicted_state), vlm_reasoning, confidence, inference_latency_ms

    def _infer_local(self, color_frame: np.ndarray, start_t: float) -> tuple[str, Any, float | None, float]:
        """Executes in-process prediction via local SemanticDrivingPredictor.

        Returns:
            Tuple of (predicted_state, reasoning, confidence, inference_latency_ms).
        """
        res = self.predictor.predict(frame=color_frame)
        if isinstance(res, tuple):
            predicted_state, inference_latency_ms = res
        else:
            predicted_state = res
            inference_latency_ms = (time.time() - start_t) * 1000.0

        vlm_reasoning = getattr(self.predictor, "last_predict_details", None)
        confidence = None
        if isinstance(vlm_reasoning, dict):
            confidence = vlm_reasoning.get("confidence")

        return str(predicted_state), vlm_reasoning, confidence, float(inference_latency_ms)

    def _normalize_state(self, raw_state: str) -> str:
        """Maps raw prediction labels to valid uppercase FSM state names."""
        norm = raw_state.strip().upper() if isinstance(raw_state, str) else "DEFAULT"

        if norm in ("NONE", "LANE-KEEPING", "LANE_KEEPING", "DEFAULT"):
            return "DEFAULT"

        valid_states = {s.value.upper() for s in FsmStates}
        return norm if norm in valid_states else "DEFAULT"

    def _update_debounce(
        self, norm_state: str, current_fsm_state: str, current_duration: float
    ) -> None:
        """Applies sliding window debouncing and publishes stable state when consensus is reached.

        Debouncing is applied strictly when exiting an active state (i.e. transitioning from
        a non-DEFAULT state to DEFAULT or another state). Entering states takes effect immediately.
        """
        is_exiting = (
            current_fsm_state.upper() != "DEFAULT"
            and norm_state.upper() != current_fsm_state.upper()
        )

        if is_exiting:
            section = current_fsm_state.upper()
            k = self.debounce_windows.get(section, 2)
        else:
            # Entering states or remaining in current state is immediate
            k = 1

        # Clear other state queues so only consecutive identical predictions build consensus
        for st in list(self.debounce_queues.keys()):
            if st != norm_state:
                self.debounce_queues[st].clear()

        dq = self.debounce_queues.get(norm_state)
        if dq is None or dq.maxlen != k:
            old_items = list(dq) if dq else []
            dq = collections.deque(old_items, maxlen=k)
            self.debounce_queues[norm_state] = dq

        now = time.time()
        # Age out old predictions exceeding vlm_max_age_s
        if self.vlm_max_age_s is not None:
            while dq and (now - dq[0][1]) > self.vlm_max_age_s:
                dq.popleft()

        dq.append((norm_state, now))

        if len(dq) == k and all(x[0] == norm_state for x in dq):
            if norm_state != self.last_stable_state:
                self.last_stable_state = norm_state
                out_key = self.process_id.lower()
                prev_data = self.var.get_data("output", out_key) or {}
                prev_data.update({
                    "stable_state": norm_state,
                    "duration_s": round(current_duration, 2),
                    "run_duration_s": round(current_duration, 2),
                    "timestamp": time.time(),
                })
                self.var.set_data("output", out_key, prev_data)
                self.log.info(
                    f"Published stable_state={norm_state} to Redis (Debounced exit: {is_exiting}, window: {k}, Run duration: {current_duration:.2f}s)"
                )

    def main(self) -> None:
        """Main execution loop for frame capture, inference, latency logging, and debouncing."""
        now = time.time()
        effective_interval = self.request_interval + self.error_backoff
        if (now - self.last_request_time) < effective_interval:
            return

        color_frame, latency = self.var.get_stream_frame("front", "color")

        if color_frame is None:
            self.log.debug("No color frame received yet.")
            return

        if not self.api_url and self.predictor is None:
            self.log.warning("Neither VLM API URL (vlm_api_url / THESIS_API_URL) nor local Predictor is initialized.")
            return

        current_state = self._get_current_state()
        self.last_request_time = now
        current_duration = (now - self.run_start_time) if self.run_start_time else 0.0
        start_t = now

        try:
            if self.api_url:
                predicted_state, vlm_reasoning, confidence, infer_latency_ms = self._infer_remote(
                    color_frame, start_t
                )
            else:
                predicted_state, vlm_reasoning, confidence, infer_latency_ms = self._infer_local(
                    color_frame, start_t
                )

            # Success: reset error backoff
            self.error_backoff = 0.0

            # Display-level normalization
            display_state = "LANE-KEEPING" if predicted_state.upper() == "NONE" else predicted_state

            # Compute latencies
            cam_latency_ms = (latency * 1000.0) if latency is not None else 0.0
            e2e_latency_ms = cam_latency_ms + infer_latency_ms

            # Publish diagnostic telemetry to Redis
            out_key = self.process_id.lower()
            prediction_ts = time.time()
            self.var.set_data("output", out_key, {
                "predicted_state": display_state,
                "current_state": current_state,
                "vlm_reasoning": vlm_reasoning,
                "confidence": confidence,
                "vlm_model": self.vlm_model,
                "latency_ms": round(e2e_latency_ms, 2),
                "inference_latency_ms": round(infer_latency_ms, 2),
                "camera_latency_ms": round(cam_latency_ms, 2),
                "e2e_latency_ms": round(e2e_latency_ms, 2),
                "duration_s": round(current_duration, 2),
                "run_duration_s": round(current_duration, 2),
                "prediction_timestamp": prediction_ts,
                "timestamp": time.time(),
            })

            self.log.info(
                f"Current: {current_state} -> Predicted: {display_state} | E2E: {e2e_latency_ms:.1f}ms "
                f"(Cam: {cam_latency_ms:.1f}ms, Infer: {infer_latency_ms:.1f}ms) | "
                f"Run: {current_duration:.1f}s"
            )

            # Debounce and publish stable FSM transitions (debouncing exit transitions)
            norm_state = self._normalize_state(predicted_state)
            self._update_debounce(norm_state, current_state, current_duration)

        except Exception as exc:
            self.error_backoff = min(self.error_backoff + 2.0, 10.0)
            self.log.error(
                f"SemanticDriving inference error: {exc} "
                f"(backoff +{self.error_backoff:.1f}s)"
            )

            # Publish the failed inference for diagnostic evaluation.
            # Preserve the previous stable semantic state and its timestamp,
            # but do not refresh them because no new semantic prediction exists.
            out_key = self.process_id.lower()
            prev_data = self.var.get_data("output", out_key) or {}

            error_data = {
                "predicted_state": "ERROR",
                "current_state": current_state,
                "vlm_reasoning": {
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                "confidence": None,
                "vlm_model": self.vlm_model,
                "duration_s": round(current_duration, 2),
                "run_duration_s": round(current_duration, 2),
                "prediction_timestamp": time.time(),
            }

            # Preserve the last valid stable-state evidence without making it appear newer.
            if "stable_state" in prev_data:
                error_data["stable_state"] = prev_data["stable_state"]

            if "timestamp" in prev_data:
                error_data["timestamp"] = prev_data["timestamp"]

            self.var.set_data("output", out_key, error_data)

    def stop(self, yet_run: bool = False) -> None:
        """Stops the process and closes file logging handlers cleanly."""
        if self.run_start_time:
            total_duration = time.time() - self.run_start_time
            self.log.info(f"SemanticDrivingProcess stopped. Total run duration: {total_duration:.2f}s")
        if self.file_handler is not None:
            self.file_handler.flush()
        if self.session is not None:
            try:
                self.session.close()
            except Exception:
                pass
            self.session = None
        super().stop(yet_run)


if __name__ == "__main__":
    proc = SemanticDrivingProcess("semantic_driving")
    proc.start()

