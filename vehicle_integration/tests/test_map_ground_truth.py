"""Unit test suite for MapGroundTruth automated VLM evaluation."""

import os
import tempfile
import unittest

from tools.tracker.config import CSV_HEADER, VLM_CSV_HEADER
from tools.tracker.map_ground_truth import MapGroundTruth
from tools.tracker.storage import ExperimentTracker


class TestMapGroundTruth(unittest.TestCase):

    def setUp(self):
        self.map_gt = MapGroundTruth(config_path="config/ground_truth_map.yaml", map_name="lab_track_2026")

    def test_state_normalization(self):
        self.assertEqual(MapGroundTruth.normalize_state("none"), "LANE_KEEPING")
        self.assertEqual(MapGroundTruth.normalize_state("lane-keeping"), "LANE_KEEPING")
        self.assertEqual(MapGroundTruth.normalize_state("default"), "LANE_KEEPING")
        self.assertEqual(MapGroundTruth.normalize_state("intersection"), "INTERSECTION")
        self.assertEqual(MapGroundTruth.normalize_state("ROUNDABOUT"), "ROUNDABOUT")

    def test_point_in_polygon(self):
        poly = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
        self.assertTrue(MapGroundTruth.is_point_in_polygon(1.0, 1.0, poly))
        self.assertFalse(MapGroundTruth.is_point_in_polygon(3.0, 3.0, poly))

    def test_plain_lane_evaluation(self):
        # Point on plain road far from any feature zone (e.g., x=7.0, y=5.0)
        res_tn = self.map_gt.evaluate_sample(
            pred_state="LANE_KEEPING", current_fsm_state="lane_keeping", x=7.0, y=5.0, yaw=0.0, scenario="normal"
        )
        self.assertEqual(res_tn["classification_category"], "TN")
        self.assertTrue(res_tn["is_valid"])
        self.assertFalse(res_tn["is_hallucination"])
        self.assertEqual(res_tn["classification_verdict"], "VALID_LANE_KEEPING")
        self.assertEqual(res_tn["lighting_condition"], "daylight")

        res_fp = self.map_gt.evaluate_sample(
            pred_state="ROUNDABOUT", current_fsm_state="lane_keeping", x=7.0, y=5.0, yaw=0.0, scenario="night_driving"
        )
        self.assertEqual(res_fp["classification_category"], "FP")
        self.assertFalse(res_fp["is_valid"])
        self.assertTrue(res_fp["is_hallucination"])
        self.assertEqual(res_fp["classification_verdict"], "HALLUCINATION_PHANTOM")
        self.assertEqual(res_fp["lighting_condition"], "night")

    def test_approach_buffer_evaluation(self):
        # Point in approach buffer of south intersection (x=1.0, y=0.5 approaching [1.8-5.5, 0.0-1.4] facing yaw=0)
        res_tp = self.map_gt.evaluate_sample(
            pred_state="INTERSECTION", current_fsm_state="lane_keeping", x=1.0, y=0.5, yaw=0.0
        )
        self.assertEqual(res_tp["classification_category"], "TP")
        self.assertEqual(res_tp["classification_verdict"], "VALID_ANTICIPATION")
        self.assertTrue(res_tp["is_valid"])
        self.assertFalse(res_tp["is_hallucination"])

        res_tn = self.map_gt.evaluate_sample(
            pred_state="LANE_KEEPING", current_fsm_state="lane_keeping", x=1.0, y=0.5, yaw=0.0
        )
        self.assertEqual(res_tn["classification_category"], "TN")
        self.assertEqual(res_tn["classification_verdict"], "VALID_LANE_APPROACH")
        self.assertTrue(res_tn["is_valid"])
        self.assertFalse(res_tn["is_hallucination"])

    def test_core_zone_evaluation(self):
        # Point inside south intersection (x=3.5, y=0.5)
        res_tp = self.map_gt.evaluate_sample(
            pred_state="INTERSECTION", current_fsm_state="intersection", x=3.5, y=0.5
        )
        self.assertEqual(res_tp["classification_category"], "TP")
        self.assertEqual(res_tp["classification_verdict"], "VALID_CORE")
        self.assertTrue(res_tp["is_valid"])

        res_fn = self.map_gt.evaluate_sample(
            pred_state="LANE_KEEPING", current_fsm_state="intersection", x=3.5, y=0.5
        )
        self.assertEqual(res_fn["classification_category"], "FN")
        self.assertEqual(res_fn["classification_verdict"], "MISSED_DETECTION")
        self.assertTrue(res_fn["is_missed"])
        self.assertFalse(res_fn["is_hallucination"])

        res_fp = self.map_gt.evaluate_sample(
            pred_state="PARKING", current_fsm_state="intersection", x=3.5, y=0.5
        )
        self.assertEqual(res_fp["classification_category"], "FP")
        self.assertTrue(res_fp["is_hallucination"])
        self.assertEqual(res_fp["classification_verdict"], "HALLUCINATION_WRONG_STATE")

    def test_trial_evaluation_and_storage(self):
        vlm_samples = [
            {"predicted_state": "LANE_KEEPING", "current_state": "lane_keeping", "location": {"x": 7.0, "y": 5.0}, "timestamp_s": 2.0},
            {"predicted_state": "INTERSECTION", "current_state": "lane_keeping", "location": {"x": 1.0, "y": 0.5, "yaw": 0.0}, "timestamp_s": 5.0},
            {"predicted_state": "INTERSECTION", "current_state": "intersection", "location": {"x": 3.5, "y": 0.5}, "timestamp_s": 8.0},
            {"predicted_state": "ROUNDABOUT", "current_state": "lane_keeping", "location": {"x": 7.0, "y": 5.0}, "timestamp_s": 12.0},
        ]
        res = self.map_gt.evaluate_trial(vlm_samples, scenario="night_driving")
        self.assertEqual(res["vlm_total_outputs_count"], 4)
        self.assertEqual(res["vlm_hallucination_count"], 1)
        self.assertEqual(res["vlm_hallucination_rate"], 25.0)
        self.assertEqual(res["vlm_true_positives"], 2)
        self.assertEqual(res["vlm_true_negatives"], 1)
        self.assertAlmostEqual(res["vlm_precision"], 66.7, places=1)
        self.assertEqual(res["vlm_recall"], 100.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "live_eval.csv")
            vlm_csv_path = os.path.join(tmpdir, "vlm_eval.csv")
            tracker = ExperimentTracker(csv_path, vlm_csv_path)

            trial_meta = {
                "trial_timestamp": "2026-09-07 20:30:00",
                "setup_id": "3",
                "setup_name": "Setup 3",
                "scenario": "night_driving",
                "trial_number": 1,
            }
            tracker.append_vlm_evaluations(trial_meta, res["evaluated_records"])

            self.assertTrue(os.path.exists(vlm_csv_path))
            with open(vlm_csv_path, "r") as f:
                lines = f.readlines()
                self.assertEqual(len(lines), 5)


if __name__ == "__main__":
    unittest.main()
