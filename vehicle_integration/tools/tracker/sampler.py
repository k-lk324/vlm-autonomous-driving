"""Redis metrics sampler: tracks latencies, FSM transitions, and vehicle locations."""

import json
import math
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import redis
except ImportError:
    redis = None


class TrialSampler:
    """Samples latencies and tracks FSM state transitions and vehicle locations from Redis."""

    def __init__(self, host: str = "localhost", port: int = 6379, password: Optional[str] = None):
        self.host = host
        self.port = port
        self.password = password
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.vlm_e2e: List[float] = []
        self.vlm_infer: List[float] = []
        self.yoloe_e2e: List[float] = []
        self.yoloe_infer: List[float] = []
        self.state_changes: List[Dict[str, Any]] = []
        self.trajectory: List[Dict[str, float]] = []
        self.vlm_outputs: List[Dict[str, Any]] = []
        self._last_vlm_timestamp: Optional[float] = None
        self.current_state: Optional[str] = None
        self.start_time: float = 0.0
        self.client = None
        self.connected = False

        if redis:
            try:
                self.client = redis.StrictRedis(
                    host=host, port=port, password=password, socket_timeout=1.0
                )
                self.client.ping()
                self.connected = True
            except Exception:
                self.connected = False

    def start(self, start_time: float) -> None:
        self.start_time = start_time
        self.vlm_e2e.clear()
        self.vlm_infer.clear()
        self.yoloe_e2e.clear()
        self.yoloe_infer.clear()
        self.state_changes.clear()
        self.trajectory.clear()
        self.vlm_outputs.clear()
        self._last_vlm_timestamp = None
        self.current_state = None
        if self.connected and self.client:
            self.running = True
            self.thread = threading.Thread(target=self._poll_loop, daemon=True)
            self.thread.start()

    def _get_data(self, data_type: str, category: str) -> Optional[Any]:
        """Queries Redis supporting standard BFMC string keys, hash tables, and raw keys."""
        if not self.client:
            return None
        try:
            # 1. BFMC RedisHandler standard key format: "{data_type}_{category}_data"
            raw = self.client.get(f"{data_type}_{category}_data")
            if raw:
                return json.loads(raw.decode("utf-8"))
            # 2. Hash key fallback: hget(data_type, category)
            raw_hash = self.client.hget(data_type, category)
            if raw_hash:
                return json.loads(raw_hash.decode("utf-8"))
            # 3. Direct/colon key fallback
            raw_colon = self.client.get(f"{data_type}:{category}") or self.client.get(category)
            if raw_colon:
                return json.loads(raw_colon.decode("utf-8"))
        except Exception:
            pass
        return None

    def _get_location(self) -> Dict[str, float]:
        """Queries vehicle coordinates from TC and heading from IMU."""
        try:
            d = self._get_data("input", "tc")
            if not isinstance(d, dict) or "x" not in d or "y" not in d:
                return {}

            loc = {
                "x": round(float(d["x"]), 3),
                "y": round(float(d["y"]), 3),
            }

            imu = self._get_data("input", "imu")
            if (
                isinstance(imu, dict)
                and imu.get("yaw") is not None
            ):
                yaw_deg = float(imu["yaw"])
                loc["yaw"] = round(math.radians(yaw_deg), 3)

            return loc

        except (TypeError, ValueError):
            return {}

    def _poll_loop(self) -> None:
        while self.running:
            try:
                elapsed = round(time.time() - self.start_time, 2)
                loc = self._get_location()
                if loc and "x" in loc and "y" in loc:
                    # Append location if trajectory is empty or moved >= 5cm or elapsed by >= 0.5s
                    if (
                        not self.trajectory
                        or (abs(loc["x"] - self.trajectory[-1]["x"]) > 0.05 or abs(loc["y"] - self.trajectory[-1]["y"]) > 0.05)
                        or (elapsed - self.trajectory[-1].get("t", 0.0) >= 0.5)
                    ):
                        self.trajectory.append({"x": loc["x"], "y": loc["y"], "t": elapsed, "yaw": loc.get("yaw")})

                # VLM Semantic Driving Outputs and Latencies
                sd_data = self._get_data("output", "semantic_driving")
                if sd_data and isinstance(sd_data, dict):
                    # Use the raw prediction timestamp to identify new completed
                    # inferences. ``timestamp`` follows the debounced stable-state
                    # confirmation time and may intentionally remain unchanged across
                    # contradictory raw predictions, so it must not be the primary key
                    # for per-inference sampling.
                    vlm_ts = (
                        sd_data.get("prediction_timestamp")
                        or sd_data.get("timestamp")
                        or sd_data.get("run_duration_s")
                    )
                    if vlm_ts is not None and vlm_ts != self._last_vlm_timestamp:
                        self._last_vlm_timestamp = vlm_ts
                        if "e2e_latency_ms" in sd_data:
                            self.vlm_e2e.append(float(sd_data["e2e_latency_ms"]))
                        if "inference_latency_ms" in sd_data:
                            self.vlm_infer.append(float(sd_data["inference_latency_ms"]))

                        pred_st = str(sd_data.get("predicted_state", "DEFAULT"))
                        cur_st = str(sd_data.get("current_state", "DEFAULT"))
                        conf = sd_data.get("confidence")
                        reasoning = sd_data.get("vlm_reasoning", "")
                        e2e_lat = sd_data.get("e2e_latency_ms")
                        inf_lat = sd_data.get("inference_latency_ms")

                        self.vlm_outputs.append({
                            "timestamp_s": elapsed,
                            "prediction_timestamp": vlm_ts,
                            "predicted_state": pred_st,
                            "current_state": cur_st,
                            "confidence": conf,
                            "vlm_reasoning": reasoning,
                            "e2e_latency_ms": e2e_lat,
                            "inference_latency_ms": inf_lat,
                            "location": dict(loc) if loc else {},
                        })

                # YOLOE Detection Latencies
                yoloe_data = self._get_data("output", "yoloe_det")
                if yoloe_data and isinstance(yoloe_data, dict):
                    if "e2e_latency_ms" in yoloe_data:
                        self.yoloe_e2e.append(float(yoloe_data["e2e_latency_ms"]))
                    if "inference_latency_ms" in yoloe_data:
                        self.yoloe_infer.append(float(yoloe_data["inference_latency_ms"]))

                # FSM State Tracking
                fsm_dict = self._get_data("output", "fsm")
                detected_state = None
                if fsm_dict and isinstance(fsm_dict, dict):
                    states = fsm_dict.get("states", [])
                    if states:
                        detected_state = str(states[-1]).lower()

                if not detected_state:
                    cur_dict = self._get_data("output", "current_state")
                    if cur_dict and isinstance(cur_dict, dict):
                        detected_state = str(cur_dict.get("value", "")).lower()

                if detected_state and detected_state != self.current_state:
                    if self.current_state is not None:
                        self.state_changes.append({
                            "from_state": self.current_state,
                            "to_state": detected_state,
                            "timestamp_s": elapsed,
                            "location": loc,
                        })
                    self.current_state = detected_state
            except Exception:
                pass
            time.sleep(0.1)

    def stop(self) -> None:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def get_stats(self) -> Dict[str, str]:
        def _avg(lst: List[float]) -> str:
            return str(round(sum(lst) / len(lst), 2)) if lst else ""

        return {
            "vlm_mean_e2e_latency_ms": _avg(self.vlm_e2e),
            "vlm_mean_infer_latency_ms": _avg(self.vlm_infer),
            "yoloe_mean_e2e_latency_ms": _avg(self.yoloe_e2e),
            "yoloe_mean_infer_latency_ms": _avg(self.yoloe_infer),
        }

    def get_state_changes(self) -> List[Dict[str, Any]]:
        return list(self.state_changes)

    def get_trajectory(self) -> List[Dict[str, float]]:
        return list(self.trajectory)

    def get_vlm_outputs(self) -> List[Dict[str, Any]]:
        return list(self.vlm_outputs)
