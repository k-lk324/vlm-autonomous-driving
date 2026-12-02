import unittest
import os
import json
import shutil
import tempfile
import pandas as pd

from src.core.evaluator import Evaluator
from src.core.evaluation import (
    compute_classification_metrics,
    compute_confidence_metrics,
    save_confusion_matrix_heatmap,
    save_calibration_curve_plot
)


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_average_latency_inclusion(self):
        predictions = [
            {"frame_name": "frame_1", "prediction": "INTERSECTION", "ground_truth": "INTERSECTION", "latency_ms": 150.0},
            {"frame_name": "frame_2", "prediction": "NONE", "ground_truth": "NONE", "latency_ms": 250.0},
            {"frame_name": "frame_3", "prediction": "PARKING", "ground_truth": "PARKING", "latency_ms": 200.0}
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        self.assertTrue(os.path.exists(metrics_file))

        with open(metrics_file, "r") as f:
            report = json.load(f)

        # Average of 150, 250, and 200 is 200
        self.assertIn("average_latency_ms", report)
        self.assertAlmostEqual(report["average_latency_ms"], 200.0)

    def test_confidence_metrics_well_calibrated(self):
        # Scenario where lower confidence reliably indicates wrong prediction
        predictions = [
            {"frame_name": f"f_{i}", "prediction": "INTERSECTION", "ground_truth": "INTERSECTION", "confidence": 0.95}
            for i in range(5)
        ] + [
            {"frame_name": f"f_err_{i}", "prediction": "NONE", "ground_truth": "INTERSECTION", "confidence": 0.35}
            for i in range(5)
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        conf_file = os.path.join(self.temp_dir, "confidence_metrics.txt")
        
        self.assertTrue(os.path.exists(metrics_file))
        self.assertTrue(os.path.exists(conf_file))

        with open(conf_file, "r") as f:
            conf_report = json.load(f)

        self.assertIn("confidence_metrics", conf_report)
        conf_metrics = conf_report["confidence_metrics"]

        self.assertAlmostEqual(conf_metrics["mean_confidence_correct"], 0.95, places=2)
        self.assertAlmostEqual(conf_metrics["mean_confidence_incorrect"], 0.35, places=2)
        self.assertAlmostEqual(conf_metrics["confidence_gap"], 0.60, places=2)
        self.assertGreater(conf_metrics["point_biserial_correlation"], 0.8)
        self.assertEqual(conf_metrics["overconfident_error_count_80"], 0)
        self.assertEqual(conf_metrics["overconfident_error_rate_80"], 0.0)
        self.assertEqual(conf_metrics["diagnosis"], "CALIBRATED_ERROR_AWARE")
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "calibration_curve.png")))

    def test_confidence_metrics_confident_hallucination(self):
        # Scenario where the model confidently hallucinates on errors
        predictions = [
            {"frame_name": f"f_{i}", "prediction": "INTERSECTION", "ground_truth": "INTERSECTION", "confidence": 0.90}
            for i in range(3)
        ] + [
            {"frame_name": f"f_halluc_{i}", "prediction": "PARKING", "ground_truth": "NONE", "confidence": 0.98}
            for i in range(5)
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        conf_file = os.path.join(self.temp_dir, "confidence_metrics.txt")
        self.assertTrue(os.path.exists(conf_file))

        with open(conf_file, "r") as f:
            conf_report = json.load(f)

        self.assertIn("confidence_metrics", conf_report)
        conf_metrics = conf_report["confidence_metrics"]

        self.assertGreaterEqual(conf_metrics["overconfident_error_rate_80"], 0.80)
        self.assertEqual(conf_metrics["overconfident_error_count_80"], 5)
        self.assertEqual(conf_metrics["diagnosis"], "CONFIDENTLY_HALLUCINATING")
        self.assertLess(conf_metrics["point_biserial_correlation"], 0.0)  # Inverted correlation
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "calibration_curve.png")))

    def test_two_pass_confidence_metrics(self):
        predictions = [
            {
                "frame_name": "frame_1",
                "prediction": "INTERSECTION",
                "confidence": 0.90,
                "pass1_prediction": "NONE",
                "pass1_confidence": 0.40,
                "pass2_prediction": "INTERSECTION",
                "pass2_confidence": 0.90,
                "pass2_triggered": True,
                "ground_truth": "INTERSECTION",
                "latency_ms": 300.0
            }
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        conf_file = os.path.join(self.temp_dir, "confidence_metrics.txt")

        with open(metrics_file, "r") as f:
            report = json.load(f)
        with open(conf_file, "r") as f:
            conf_report = json.load(f)

        self.assertIn("pass1_metrics", report)
        self.assertIn("pass2_metrics", report)
        self.assertIn("refinement_summary", report)
        self.assertIn("confidence_metrics", conf_report)
        self.assertIn("pass1_confidence_metrics", conf_report)
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "confusion_matrix_pass1.png")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "confusion_matrix_pass2.png")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "calibration_curve_pass1.png")))

    def test_omit_pass2_metrics_when_pass2_disabled(self):
        predictions = [
            {
                "frame_name": "frame_1",
                "prediction": "INTERSECTION",
                "confidence": 0.90,
                "pass1_prediction": "INTERSECTION",
                "pass1_confidence": 0.90,
                "pass2_prediction": None,
                "pass2_confidence": None,
                "pass2_triggered": False,
                "ground_truth": "INTERSECTION",
                "latency_ms": 150.0
            }
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        conf_file = os.path.join(self.temp_dir, "confidence_metrics.txt")

        with open(metrics_file, "r") as f:
            report = json.load(f)
        with open(conf_file, "r") as f:
            conf_report = json.load(f)

        self.assertNotIn("pass1_metrics", report)
        self.assertNotIn("pass2_metrics", report)
        self.assertNotIn("refinement_summary", report)
        self.assertNotIn("pass1_confidence_metrics", conf_report)
        self.assertIn("confidence_metrics", conf_report)
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "confusion_matrix_pass1.png")))
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "confusion_matrix_pass2.png")))
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "calibration_curve_pass1.png")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "confusion_matrix.png")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "calibration_curve.png")))

    def test_backward_compatibility_missing_confidence(self):
        predictions = [
            {"frame_name": "frame_1", "prediction": "INTERSECTION", "ground_truth": "INTERSECTION"},
            {"frame_name": "frame_2", "prediction": "NONE", "ground_truth": "NONE"}
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        conf_file = os.path.join(self.temp_dir, "confidence_metrics.txt")

        self.assertTrue(os.path.exists(metrics_file))
        # confidence_metrics.txt should not be generated if confidence is absent
        self.assertFalse(os.path.exists(conf_file))
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir, "calibration_curve.png")))

    def test_backward_compatibility_missing_latency(self):
        predictions = [
            {"frame_name": "frame_1", "prediction": "INTERSECTION", "ground_truth": "INTERSECTION"},
            {"frame_name": "frame_2", "prediction": "NONE", "ground_truth": "NONE"}
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        metrics_file = os.path.join(self.temp_dir, "metrics.txt")
        self.assertTrue(os.path.exists(metrics_file))

        with open(metrics_file, "r") as f:
            report = json.load(f)

        self.assertNotIn("average_latency_ms", report)

    def test_direct_submodule_helpers(self):
        # Direct verification of classification and confidence standalone functions
        df = pd.DataFrame([
            {"prediction": "INTERSECTION", "ground_truth": "INTERSECTION", "confidence": 0.90, "latency_ms": 100.0},
            {"prediction": "NONE", "ground_truth": "ROUNDABOUT", "confidence": 0.40, "latency_ms": 150.0}
        ])

        classes = ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]
        cls_metrics = compute_classification_metrics(df, "prediction", classes)
        self.assertEqual(cls_metrics["total_samples"], 2)
        self.assertEqual(cls_metrics["raw_accuracy"], 0.5)

        conf_metrics = compute_confidence_metrics(df, "prediction", "confidence")
        self.assertIsNotNone(conf_metrics)
        self.assertEqual(conf_metrics["correct_samples"], 1)
        self.assertEqual(conf_metrics["incorrect_samples"], 1)
        self.assertAlmostEqual(conf_metrics["mean_confidence_correct"], 0.90)
        self.assertAlmostEqual(conf_metrics["mean_confidence_incorrect"], 0.40)

    def test_error_diagnosis_generation_network_failures(self):
        predictions = [
            {
                "frame_name": "f1.jpg",
                "prediction": "INTERSECTION",
                "ground_truth": "INTERSECTION",
                "latency_ms": 120.0,
                "error_type": None,
                "error_message": None
            },
            {
                "frame_name": "f2.jpg",
                "prediction": "ERROR",
                "ground_truth": "ROUNDABOUT",
                "latency_ms": 0.0,
                "error_type": "NETWORK_RATE_LIMIT",
                "error_message": "Gemini API HTTP 429 Rate Limit Exceeded after 5 retries."
            },
            {
                "frame_name": "f3.jpg",
                "prediction": "ERROR",
                "ground_truth": "PARKING",
                "latency_ms": 0.0,
                "error_type": "NETWORK_TIMEOUT",
                "error_message": "Request timed out after 60 seconds."
            }
        ]

        evaluator = Evaluator(self.temp_dir)
        evaluator.generate_report(predictions)

        # Check errors.json
        errors_json_path = os.path.join(self.temp_dir, "errors.json")
        self.assertTrue(os.path.exists(errors_json_path))
        with open(errors_json_path) as f:
            err_data = json.load(f)
        self.assertEqual(len(err_data), 2)
        self.assertEqual(err_data[0]["error_type"], "NETWORK_RATE_LIMIT")
        self.assertEqual(err_data[1]["error_type"], "NETWORK_TIMEOUT")

        # Check errors_summary.txt
        summary_path = os.path.join(self.temp_dir, "errors_summary.txt")
        self.assertTrue(os.path.exists(summary_path))
        with open(summary_path) as f:
            summary_text = f.read()
        self.assertIn("NETWORK_RATE_LIMIT", summary_text)
        self.assertIn("NETWORK_TIMEOUT", summary_text)
        self.assertIn("Total Errors Recorded   : 2", summary_text)

        # Check error_breakdown in metrics.txt
        metrics_path = os.path.join(self.temp_dir, "metrics.txt")
        with open(metrics_path) as f:
            metrics_data = json.load(f)
        self.assertIn("error_breakdown", metrics_data)
        self.assertEqual(metrics_data["error_breakdown"]["total_errors"], 2)
        self.assertEqual(metrics_data["error_breakdown"]["by_type"]["NETWORK_RATE_LIMIT"], 1)
        self.assertEqual(metrics_data["error_breakdown"]["by_type"]["NETWORK_TIMEOUT"], 1)


if __name__ == "__main__":
    unittest.main()
