"""
src/core/prediction/raw_logger.py

Dedicated raw prediction logger with automatic size-based log rotation.
Appends frame inference responses to JSONL and rotates when exceeding a configurable size threshold.
"""

import os
import json
import logging
from typing import Dict, Any, Optional


class RawPredictionLogger:
    """Manages raw prediction JSONL logging with automatic size-based rotation."""

    def __init__(self, log_dir: str = "logs/", max_bytes: int = 5 * 1024 * 1024):
        """
        Initializes the raw prediction logger.

        Args:
            log_dir (str): Directory where log files are stored. Defaults to "logs/".
            max_bytes (int): Maximum size before rotation in bytes. Defaults to 5MB.
        """
        self.log_dir = log_dir
        self.max_bytes = max_bytes
        self.log_path = os.path.join(self.log_dir, "raw_predictions.jsonl")
        self.logger = logging.getLogger(__name__)
        os.makedirs(self.log_dir, exist_ok=True)

    def log(
        self,
        frame_id: str,
        latency_ms: float,
        final_state: str,
        confidence: Optional[float],
        raw_response: str,
        error: Optional[str] = None
    ) -> None:
        """
        Logs a single inference prediction entry to raw_predictions.jsonl with rotation check.

        Args:
            frame_id (str): Unique identifier for the evaluated frame.
            latency_ms (float): Inference execution latency in milliseconds.
            final_state (str): Final assigned driving state string.
            confidence (Optional[float]): Extracted confidence score.
            raw_response (str): Unparsed raw text output from the language model.
            error (Optional[str]): Error category or description if an error occurred.
        """
        log_entry = {
            "frame_id": frame_id,
            "latency_ms": latency_ms,
            "final_state": final_state,
            "confidence": confidence,
            "raw_response": raw_response,
            "error": error
        }
        self.append_entry(log_entry)

    def append_entry(self, entry: Dict[str, Any], max_bytes: Optional[int] = None) -> None:
        """
        Appends a structured dictionary entry to the log file, rotating if file size exceeds threshold.

        Args:
            entry (Dict[str, Any]): Dictionary record to append as a JSON line.
            max_bytes (Optional[int]): Override threshold for file size rotation.
        """
        limit = max_bytes if max_bytes is not None else self.max_bytes

        if os.path.exists(self.log_path) and os.path.getsize(self.log_path) >= limit:
            backup_path = f"{self.log_path}.1"
            if os.path.exists(backup_path):
                try:
                    os.remove(backup_path)
                except OSError:
                    pass
            try:
                os.replace(self.log_path, backup_path)
            except OSError:
                pass

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            self.logger.error(f"Failed writing raw prediction log entry for {entry.get('frame_id')}: {e}")
