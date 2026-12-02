"""
src/publish/telemetryLogger.py

Asynchronous, non-blocking telemetry logging system for thesis evaluation.
Writes ISO 8601 timestamps, camera frame IDs, object detection bounding boxes,
and VLM reasoning outputs to JSON Lines (.jsonl) and CSV (.csv) files.
"""

from __future__ import annotations

import csv
import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class TelemetryRecord:
    camera_frame_id: int
    pipeline_config: str
    vlm_model: str
    scenario: str
    gps_disabled: bool
    object_detection_bounding_boxes: List[Dict[str, Any]]
    vlm_reasoning_output: Optional[Dict[str, Any] | str] = None
    vehicle_telemetry: Optional[Dict[str, Any]] = None
    system_timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        if not self.system_timestamp:
            now = datetime.now(timezone.utc)
            self.system_timestamp = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        
        # Ensure VLM reasoning output is strictly null for Baseline and Config A, or when VLM is disabled
        norm_mode = str(self.pipeline_config).strip().lower()
        norm_vlm = str(self.vlm_model).strip().lower()
        if norm_mode in ("baseline", "config_a", "1", "2") or norm_vlm in ("none", "null", ""):
            vlm_out = None
        else:
            vlm_out = self.vlm_reasoning_output

        return {
            "system_timestamp": self.system_timestamp,
            "camera_frame_id": self.camera_frame_id,
            "pipeline_config": self.pipeline_config,
            "vlm_model": self.vlm_model,
            "scenario": self.scenario,
            "gps_disabled": self.gps_disabled,
            "object_detection_bounding_boxes": self.object_detection_bounding_boxes or [],
            "vlm_reasoning_output": vlm_out,
            "vehicle_telemetry": self.vehicle_telemetry or {},
        }


class TelemetryLogger:
    """
    High-throughput asynchronous telemetry logging engine.
    Uses a background worker thread and thread-safe queue to ensure
    logging never blocks the real-time vehicle control loop.
    """

    CSV_HEADERS = [
        "system_timestamp",
        "camera_frame_id",
        "pipeline_config",
        "vlm_model",
        "scenario",
        "gps_disabled",
        "num_detections",
        "vlm_recommended_state",
        "vlm_confidence",
        "vehicle_speed",
        "vehicle_steer",
        "fsm_state",
    ]

    def __init__(
        self,
        output_dir: str = "outputs/telemetry",
        file_format: str = "jsonl",
        flush_interval: float = 0.5,
        session_id: Optional[str] = None,
    ) -> None:
        self.output_dir = output_dir
        self.file_format = file_format.strip().lower() if file_format else "jsonl"
        self.flush_interval = flush_interval
        self.session_id = session_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.jsonl_path = os.path.join(self.output_dir, f"telemetry_{self.session_id}.jsonl")
        self.csv_path = os.path.join(self.output_dir, f"telemetry_{self.session_id}.csv")
        
        self._queue: queue.Queue[Optional[TelemetryRecord]] = queue.Queue(maxsize=10000)
        self._running = True
        self._writer_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._writer_thread.start()

    def log_record(self, record: TelemetryRecord) -> bool:
        """
        Pushes a telemetry record into the asynchronous worker queue.
        Non-blocking to avoid stalling high-frequency perception/control loops.
        """
        if not self._running:
            return False
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            return False

    def _worker_loop(self) -> None:
        should_write_jsonl = self.file_format in ("jsonl", "both", "all")
        should_write_csv = self.file_format in ("csv", "both", "all")

        jsonl_file = open(self.jsonl_path, "a", encoding="utf-8") if should_write_jsonl else None
        csv_file = open(self.csv_path, "a", newline="", encoding="utf-8") if should_write_csv else None
        csv_writer = None
        
        if csv_file:
            # Only write header if file is empty / newly created
            if csv_file.tell() == 0:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(self.CSV_HEADERS)
                csv_file.flush()
            else:
                csv_writer = csv.writer(csv_file)

        last_flush = time.time()

        try:
            while self._running or not self._queue.empty():
                try:
                    record = self._queue.get(timeout=0.1)
                except queue.Empty:
                    now = time.time()
                    if jsonl_file and (now - last_flush > self.flush_interval):
                        jsonl_file.flush()
                    if csv_file and (now - last_flush > self.flush_interval):
                        csv_file.flush()
                    last_flush = now
                    continue

                if record is None:
                    # Received sentinel; drain any remaining items in queue before exiting
                    while not self._queue.empty():
                        try:
                            rem_rec = self._queue.get_nowait()
                            if rem_rec is not None:
                                self._write_record(rem_rec, jsonl_file, csv_writer)
                        except queue.Empty:
                            break
                    break

                self._write_record(record, jsonl_file, csv_writer)

                now = time.time()
                if now - last_flush > self.flush_interval:
                    if jsonl_file:
                        jsonl_file.flush()
                    if csv_file:
                        csv_file.flush()
                    last_flush = now

        finally:
            if jsonl_file:
                try:
                    jsonl_file.flush()
                    jsonl_file.close()
                except Exception:
                    pass
            if csv_file:
                try:
                    csv_file.flush()
                    csv_file.close()
                except Exception:
                    pass

    def _write_record(self, record: TelemetryRecord, jsonl_file, csv_writer) -> None:
        try:
            record_dict = record.to_dict()

            if jsonl_file:
                jsonl_file.write(json.dumps(record_dict) + "\n")

            if csv_writer:
                vlm_out = record_dict.get("vlm_reasoning_output")
                rec_state = ""
                rec_conf = ""
                if isinstance(vlm_out, dict):
                    rec_state = vlm_out.get("recommended_state") or vlm_out.get("predicted_state") or ""
                    rec_conf = vlm_out.get("confidence", "")
                elif vlm_out is not None:
                    rec_state = str(vlm_out)

                v_tel = record_dict.get("vehicle_telemetry") or {}

                csv_writer.writerow([
                    record_dict.get("system_timestamp", ""),
                    record_dict.get("camera_frame_id", 0),
                    record_dict.get("pipeline_config", ""),
                    record_dict.get("vlm_model", ""),
                    record_dict.get("scenario", ""),
                    record_dict.get("gps_disabled", False),
                    len(record_dict.get("object_detection_bounding_boxes") or []),
                    rec_state,
                    rec_conf if rec_conf is not None else "",
                    v_tel.get("speed", ""),
                    v_tel.get("steer", ""),
                    v_tel.get("fsm_state", ""),
                ])
        except Exception:
            pass

    def flush_and_close(self, timeout: float = 2.0) -> None:
        """
        Signals the background thread to finish writing and cleanly closes file handles.
        """
        self._running = False
        try:
            self._queue.put_nowait(None)
        except (queue.Full, Exception):
            pass
        if self._writer_thread.is_alive():
            self._writer_thread.join(timeout=timeout)

    def __del__(self) -> None:
        self.flush_and_close(timeout=1.0)
