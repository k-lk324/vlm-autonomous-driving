"""Map Ground Truth Engine: trajectory-aware automated VLM evaluation.

Loads annotated track zone polygons and applies a 3-tier spatial evaluation
(Core Zone, Approach Buffer, Plain Lane) against recorded vehicle poses.

Compared with the original implementation, this version keeps the original
YAML map unchanged but fixes two issues:

1. If several core polygons contain the same point, all corresponding states
   are treated as acceptable instead of silently selecting the first zone.
2. Approach is determined from the recorded future trajectory and the original
   ``approach_buffer_m`` distance for the upcoming core, rather than IMU yaw or
   directionless Euclidean distance to a polygon.

API/service failures and invalid poses are retained for auditability and are
excluded from TP/TN/FP/FN semantic metrics.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


class MapGroundTruth:
    """Automated ground-truth spatial evaluator for VLM predictions."""

    STATE_ALIASES = {
        "NONE": "LANE_KEEPING",
        "LANE-KEEPING": "LANE_KEEPING",
        "LANE_KEEPING": "LANE_KEEPING",
        "DEFAULT": "LANE_KEEPING",
        "INTERSECTION": "INTERSECTION",
        "ROUNDABOUT": "ROUNDABOUT",
        "PARKING": "PARKING",
        "HIGHWAY": "HIGHWAY",
        "OVERTAKE": "OVERTAKE",
        "CHANGE_LANE": "CHANGE_LANE",
    }

    def __init__(
        self,
        config_path: str = "config/ground_truth_map.yaml",
        map_name: str = "lab_track_2026",
    ):
        self.config_path = config_path
        self.map_name = map_name
        self.zones: List[Dict[str, Any]] = []
        self.default_state: str = "LANE_KEEPING"
        self.load_config(config_path, map_name)

    def load_config(self, config_path: str, map_name: str) -> None:
        """Load ground-truth zones for the selected map from YAML."""
        self.config_path = config_path
        self.map_name = map_name
        self.zones = []
        self.default_state = "LANE_KEEPING"

        if not os.path.exists(config_path):
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            map_data = data.get(map_name, {})
            self.default_state = self.normalize_state(
                map_data.get("default_state", "LANE_KEEPING")
            )
            self.zones = map_data.get("zones", []) or []
        except Exception:
            self.zones = []

    @classmethod
    def normalize_state(cls, state: Optional[str]) -> str:
        """Normalize a raw prediction label to a standard uppercase state."""
        if not state:
            return "LANE_KEEPING"
        clean = str(state).strip().upper()
        return cls.STATE_ALIASES.get(clean, clean)

    @staticmethod
    def is_point_in_polygon(
        x: float, y: float, polygon: List[List[float]]
    ) -> bool:
        """Ray-casting point-in-polygon test."""
        if len(polygon) < 3:
            return False

        inside = False
        n = len(polygon)
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        xinters = None
                        if p1y != p2y:
                            xinters = (
                                (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            )
                        if p1x == p2x or (xinters is not None and x <= xinters):
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def find_core_zones(self, x: float, y: float) -> List[Dict[str, Any]]:
        """Return *all* core zones containing ``(x, y)``.

        This deliberately avoids the old first-match/YAML-order behavior.
        """
        matches: List[Dict[str, Any]] = []
        for zone in self.zones:
            poly = zone.get("core_polygon", [])
            if poly and self.is_point_in_polygon(x, y, poly):
                matches.append(zone)
        return matches

    def find_core_zone(self, x: float, y: float) -> Optional[Dict[str, Any]]:
        """Backward-compatible helper returning the first matching core zone."""
        matches = self.find_core_zones(x, y)
        return matches[0] if matches else None

    @staticmethod
    def _zone_state(zone: Dict[str, Any], default_state: str) -> str:
        return MapGroundTruth.normalize_state(zone.get("state", default_state))

    @staticmethod
    def _join_unique(values: Sequence[str]) -> str:
        seen = []
        for value in values:
            if value and value not in seen:
                seen.append(value)
        return "|".join(seen)

    @staticmethod
    def _extract_xy(out: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        loc = out.get("location")
        if not isinstance(loc, dict):
            return None
        try:
            x = float(loc["x"])
            y = float(loc["y"])
        except (TypeError, ValueError, KeyError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return (x, y)

    def _first_future_new_core(
        self,
        poses: Sequence[Optional[Tuple[float, float]]],
        start_idx: int,
        current_states: Optional[set[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[float]]:
        """Find the first future core reached along the recorded trajectory.

        The cumulative distance is the sum of Euclidean distances between the
        available sampled positions. When ``current_states`` is provided (for a
        sample already inside a core), future cores containing only states that
        are already active are skipped; the search stops at the first core that
        introduces at least one *new* semantic state.
        """
        if start_idx < 0 or start_idx >= len(poses):
            return [], None

        start_pose = poses[start_idx]
        if start_pose is None:
            return [], None

        prev = start_pose
        travelled = 0.0
        active = current_states or set()

        for j in range(start_idx + 1, len(poses)):
            pose = poses[j]
            if pose is None:
                continue

            travelled += math.hypot(pose[0] - prev[0], pose[1] - prev[1])
            prev = pose

            zones = self.find_core_zones(pose[0], pose[1])
            if not zones:
                continue

            if active:
                new_zones = [
                    z
                    for z in zones
                    if self._zone_state(z, self.default_state) not in active
                ]
                if not new_zones:
                    continue
                zones = new_zones

            return zones, travelled

        return [], None

    def _zones_within_approach_buffer(
        self,
        zones: Sequence[Dict[str, Any]],
        travelled_m: Optional[float],
    ) -> List[Dict[str, Any]]:
        if travelled_m is None:
            return []

        accepted: List[Dict[str, Any]] = []
        for zone in zones:
            try:
                buffer_m = float(zone.get("approach_buffer_m", 1.5))
            except (TypeError, ValueError):
                buffer_m = 1.5
            if travelled_m <= buffer_m:
                accepted.append(zone)
        return accepted

    def evaluate_sample(
        self,
        pred_state: str,
        current_fsm_state: str,
        x: float,
        y: float,
        yaw: float = 0.0,
        scenario: str = "normal",
        *,
        core_zones: Optional[Sequence[Dict[str, Any]]] = None,
        approach_zones: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Evaluate one VLM output against precomputed spatial context.

        ``yaw`` is retained only for API compatibility with older callers and is
        intentionally ignored. Trajectory-aware approach zones are precomputed by
        :meth:`evaluate_trial` and supplied through ``approach_zones``.
        """
        del yaw  # explicit: orientation is no longer part of the ground truth

        norm_pred = self.normalize_state(pred_state)
        norm_fsm = self.normalize_state(current_fsm_state)
        lighting = (
            "night"
            if str(scenario).lower() in ("night_driving", "night")
            else "daylight"
        )

        if core_zones is None:
            core_zones = self.find_core_zones(x, y)
        core_zones = list(core_zones)
        approach_zones = list(approach_zones or [])

        core_states = {
            self._zone_state(zone, self.default_state) for zone in core_zones
        }
        approach_states = {
            self._zone_state(zone, self.default_state) for zone in approach_zones
        }

        if core_zones:
            zone_type = "CORE_ZONE"
            ground_truth_states = sorted(core_states)
            acceptable_states = set(core_states) | set(approach_states)
            zone_ids = [str(z.get("id", "core_zone")) for z in core_zones]
            approach_ids = [
                str(z.get("id", "approach_zone")) for z in approach_zones
            ]

            if norm_pred in core_states:
                category = "TP"
                verdict = "VALID_CORE"
                details = (
                    f"Prediction {norm_pred} matches active core state(s): "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = False
                is_missed = False
                is_valid = True
            elif norm_pred in approach_states:
                category = "TP"
                verdict = "VALID_ANTICIPATION"
                details = (
                    f"Prediction {norm_pred} validly anticipates upcoming state "
                    f"from inside active core state(s): "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = False
                is_missed = False
                is_valid = True
            elif norm_pred == "LANE_KEEPING":
                category = "FN"
                verdict = "MISSED_DETECTION"
                details = (
                    "Failed to detect active core state(s): "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = False
                is_missed = True
                is_valid = False
            else:
                category = "FP"
                verdict = "HALLUCINATION_WRONG_STATE"
                details = (
                    f"Predicted {norm_pred}; active core state(s) are "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = True
                is_missed = False
                is_valid = False

            gt_state = self._join_unique(ground_truth_states)
            lookahead_state = self._join_unique(sorted(approach_states)) or None
            zone_id = self._join_unique(zone_ids)
            if approach_ids:
                zone_id = self._join_unique(zone_ids + [f"next:{z}" for z in approach_ids])

        elif approach_zones:
            zone_type = "APPROACH_BUFFER"
            ground_truth_states = sorted(approach_states)
            acceptable_states = {"LANE_KEEPING"} | set(approach_states)
            zone_ids = [str(z.get("id", "approach_zone")) for z in approach_zones]

            if norm_pred in approach_states:
                category = "TP"
                verdict = "VALID_ANTICIPATION"
                details = (
                    f"Successfully anticipated upcoming state(s): "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = False
                is_missed = False
                is_valid = True
            elif norm_pred == "LANE_KEEPING":
                category = "TN"
                verdict = "VALID_LANE_APPROACH"
                details = (
                    "Maintained valid lane following while approaching "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = False
                is_missed = False
                is_valid = True
            else:
                category = "FP"
                verdict = "HALLUCINATION_WRONG_TYPE"
                details = (
                    f"Predicted {norm_pred} while approaching "
                    f"{', '.join(ground_truth_states)}"
                )
                is_hallucination = True
                is_missed = False
                is_valid = False

            gt_state = self._join_unique(ground_truth_states)
            lookahead_state = gt_state or None
            zone_id = self._join_unique(zone_ids)

        else:
            zone_type = "PLAIN_LANE"
            ground_truth_states = [self.default_state]
            acceptable_states = {self.default_state}
            gt_state = self.default_state
            lookahead_state = None
            zone_id = "plain_lane"

            if norm_pred == self.default_state:
                category = "TN"
                verdict = "VALID_LANE_KEEPING"
                details = "Correct normal lane-keeping recognition"
                is_hallucination = False
                is_missed = False
                is_valid = True
            else:
                category = "FP"
                verdict = "HALLUCINATION_PHANTOM"
                details = f"Predicted phantom {norm_pred} on plain road"
                is_hallucination = True
                is_missed = False
                is_valid = False

        return {
            "predicted_state": norm_pred,
            "current_fsm_state": norm_fsm,
            "ground_truth_state": gt_state,
            "acceptable_states": self._join_unique(sorted(acceptable_states)),
            "lookahead_state": lookahead_state,
            "zone_id": zone_id,
            "zone_type": zone_type,
            "classification_category": category,
            "classification_verdict": verdict,
            "is_hallucination": is_hallucination,
            "is_missed": is_missed,
            "is_valid": is_valid,
            "explanation": details,
            "lighting_condition": lighting,
        }

    def evaluate_trial(
        self,
        vlm_outputs: List[Dict[str, Any]],
        scenario: str = "normal",
    ) -> Dict[str, Any]:
        """Evaluate captured outputs and calculate aggregate spatial metrics.

        The recorded sequence itself supplies directionality for the approach
        calculation. This avoids both the old IMU-yaw convention dependency and
        the directionless distance-to-polygon fallback.
        """
        evaluated_records: List[Dict[str, Any]] = []
        tp = tn = fp = fn = 0
        unevaluable_count = 0
        api_error_count = 0

        # Pre-extract the recorded trajectory once. Invalid/missing poses remain
        # None and are skipped when accumulating distance between valid samples.
        poses: List[Optional[Tuple[float, float]]] = [
            self._extract_xy(out) for out in vlm_outputs
        ]

        # Precompute all active cores so YAML ordering never changes the label.
        all_core_zones: List[List[Dict[str, Any]]] = []
        for pose in poses:
            if pose is None:
                all_core_zones.append([])
            else:
                all_core_zones.append(self.find_core_zones(pose[0], pose[1]))

        # Precompute trajectory-aware approach/anticipation zones.
        all_approach_zones: List[List[Dict[str, Any]]] = []
        all_approach_distance: List[Optional[float]] = []

        for idx, pose in enumerate(poses):
            if pose is None:
                all_approach_zones.append([])
                all_approach_distance.append(None)
                continue

            current_core = all_core_zones[idx]
            current_states = {
                self._zone_state(zone, self.default_state)
                for zone in current_core
            }

            future_zones, travelled = self._first_future_new_core(
                poses,
                idx,
                current_states=current_states if current_core else None,
            )
            approach = self._zones_within_approach_buffer(future_zones, travelled)
            all_approach_zones.append(approach)
            all_approach_distance.append(travelled if approach else None)

        for idx, out in enumerate(vlm_outputs):
            pred = out.get("predicted_state", "DEFAULT")
            cur_fsm = out.get("current_state", "DEFAULT")
            loc = out.get("location")

            # Failed remote request: no semantic prediction exists.
            if str(pred).strip().upper() == "ERROR":
                api_error_count += 1
                unevaluable_count += 1

                record = dict(out)
                record["inference_idx"] = idx + 1
                record.update(
                    {
                        "predicted_state": "ERROR",
                        "current_fsm_state": self.normalize_state(cur_fsm),
                        "ground_truth_state": "",
                        "acceptable_states": "",
                        "lookahead_state": None,
                        "zone_id": "",
                        "zone_type": "UNEVALUABLE",
                        "classification_category": "UNEVALUABLE",
                        "classification_verdict": "UNEVALUABLE_API_ERROR",
                        "is_hallucination": False,
                        "is_missed": False,
                        "is_valid": False,
                        "explanation": (
                            "Semantic evaluation skipped because the remote VLM "
                            "request did not produce a semantic prediction."
                        ),
                        "lighting_condition": (
                            "night"
                            if str(scenario).lower() in ("night_driving", "night")
                            else "daylight"
                        ),
                        "approach_distance_m": None,
                    }
                )
                evaluated_records.append(record)
                continue

            pose = poses[idx]
            if pose is None:
                unevaluable_count += 1

                record = dict(out)
                record["inference_idx"] = idx + 1
                record.update(
                    {
                        "predicted_state": self.normalize_state(pred),
                        "current_fsm_state": self.normalize_state(cur_fsm),
                        "ground_truth_state": "",
                        "acceptable_states": "",
                        "lookahead_state": None,
                        "zone_id": "",
                        "zone_type": "UNEVALUABLE",
                        "classification_category": "UNEVALUABLE",
                        "classification_verdict": "UNEVALUABLE_NO_VALID_POSE",
                        "is_hallucination": False,
                        "is_missed": False,
                        "is_valid": False,
                        "explanation": (
                            "Map-based evaluation skipped because valid numeric "
                            "x and y were not available."
                        ),
                        "lighting_condition": (
                            "night"
                            if str(scenario).lower() in ("night_driving", "night")
                            else "daylight"
                        ),
                        "approach_distance_m": None,
                    }
                )
                evaluated_records.append(record)
                continue

            x, y = pose
            # Keep the yaw argument for compatibility but ignore it in evaluation.
            yaw = 0.0
            if isinstance(loc, dict) and loc.get("yaw") is not None:
                try:
                    yaw = float(loc["yaw"])
                except (TypeError, ValueError):
                    yaw = 0.0

            res = self.evaluate_sample(
                pred,
                cur_fsm,
                x,
                y,
                yaw,
                scenario,
                core_zones=all_core_zones[idx],
                approach_zones=all_approach_zones[idx],
            )
            res["approach_distance_m"] = all_approach_distance[idx]
            cat = res["classification_category"]

            if cat == "TP":
                tp += 1
            elif cat == "TN":
                tn += 1
            elif cat == "FP":
                fp += 1
            elif cat == "FN":
                fn += 1

            record = dict(out)
            record["inference_idx"] = idx + 1
            record.update(res)
            evaluated_records.append(record)

        total_outputs = len(vlm_outputs)
        evaluable_total = tp + tn + fp + fn

        # Project-specific false semantic activation share: FP / evaluable outputs.
        # This is intentionally not called the standard statistical FPR.
        hallucination_rate = (
            round((fp / evaluable_total) * 100.0, 1)
            if evaluable_total > 0
            else 0.0
        )
        precision = (
            round((tp / (tp + fp)) * 100.0, 1)
            if (tp + fp) > 0
            else 100.0
        )
        recall = (
            round((tp / (tp + fn)) * 100.0, 1)
            if (tp + fn) > 0
            else 100.0
        )
        f1_score = (
            round(2 * (precision * recall) / (precision + recall), 1)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "vlm_total_outputs_count": total_outputs,
            "vlm_evaluable_outputs_count": evaluable_total,
            "vlm_unevaluable_count": unevaluable_count,
            "vlm_api_error_count": api_error_count,
            "vlm_api_error_rate": (
                round((api_error_count / total_outputs) * 100.0, 1)
                if total_outputs > 0
                else 0.0
            ),
            "vlm_hallucination_count": fp,
            "vlm_hallucination_rate": hallucination_rate,
            "vlm_missed_count": fn,
            "vlm_true_positives": tp,
            "vlm_true_negatives": tn,
            "vlm_false_positives": fp,
            "vlm_false_negatives": fn,
            "vlm_precision": precision,
            "vlm_recall": recall,
            "vlm_f1_score": f1_score,
            "evaluated_records": evaluated_records,
        }
