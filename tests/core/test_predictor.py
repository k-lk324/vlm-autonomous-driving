import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.core.predictor import (
    SemanticDrivingPredictor,
    ResponseParser,
    SecondPassRefiner,
    RawPredictionLogger,
)


class TestPredictorConfidence(unittest.TestCase):
    @patch("src.core.prediction.predictor.Preprocessor")
    @patch("src.core.prediction.predictor.PromptBuilder")
    @patch("src.core.prediction.predictor.GeminiClient")
    def test_parse_and_log_response_with_confidence(self, mock_gemini, mock_pb, mock_prep):
        with patch.object(SemanticDrivingPredictor, "_initialize_llm", return_value=MagicMock()):
            predictor = SemanticDrivingPredictor(config_path="config.yaml")

        valid_json = '{"recommended_state": "INTERSECTION", "confidence": 0.92}'
        state, conf = predictor._parse_and_log_response(valid_json, "frame_test", 120.0)

        self.assertEqual(state, "INTERSECTION")
        self.assertEqual(conf, 0.92)

    @patch("src.core.prediction.predictor.Preprocessor")
    @patch("src.core.prediction.predictor.PromptBuilder")
    @patch("src.core.prediction.predictor.GeminiClient")
    def test_parse_and_log_response_regex_fallback_with_confidence(self, mock_gemini, mock_pb, mock_prep):
        with patch.object(SemanticDrivingPredictor, "_initialize_llm", return_value=MagicMock()):
            predictor = SemanticDrivingPredictor(config_path="config.yaml")

        malformed_json = 'Here is the result: recommended_state: "ROUNDABOUT", and "confidence": 0.88 with explanation.'
        state, conf = predictor._parse_and_log_response(malformed_json, "frame_test2", 150.0)

        self.assertEqual(state, "ROUNDABOUT")
        self.assertEqual(conf, 0.88)

    @patch("src.core.prediction.predictor.Preprocessor")
    @patch("src.core.prediction.predictor.PromptBuilder")
    @patch("src.core.prediction.predictor.GeminiClient")
    def test_raw_prediction_log_rotation(self, mock_gemini, mock_pb, mock_prep):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(SemanticDrivingPredictor, "_initialize_llm", return_value=MagicMock()):
                predictor = SemanticDrivingPredictor(config_path="config.yaml")
                predictor.raw_logger = RawPredictionLogger(log_dir=temp_dir, max_bytes=100)
                
                log_file = os.path.join(temp_dir, "raw_predictions.jsonl")
                backup_file = f"{log_file}.1"
                
                # Write with small max_bytes (100 bytes)
                entry1 = {"frame": "f1", "data": "x" * 120}  # ~140 bytes
                entry2 = {"frame": "f2", "data": "x" * 60}
                
                predictor._append_raw_prediction_log(entry1, max_bytes=100)
                self.assertTrue(os.path.exists(log_file))
                self.assertFalse(os.path.exists(backup_file))
                
                # File is now > 100 bytes; next append triggers rotation
                predictor._append_raw_prediction_log(entry2, max_bytes=100)
                self.assertTrue(os.path.exists(backup_file))
                self.assertTrue(os.path.exists(log_file))

    def test_response_parser_standalone(self):
        parser = ResponseParser(valid_states=["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"])
        
        # Valid case
        res1 = parser.parse('{"recommended_state": "PARKING", "confidence": 0.95}', "frame_p1")
        self.assertEqual(res1.state, "PARKING")
        self.assertEqual(res1.confidence, 0.95)
        self.assertIsNone(res1.error_type)

        # Invalid state case
        res2 = parser.parse('{"recommended_state": "FLYING_CAR", "confidence": 0.5}', "frame_p2")
        self.assertEqual(res2.state, "UNKNOWN")

        # Fallback regex case
        res3 = parser.parse('output: recommended_state: "ROUNDABOUT" confidence: 0.81', "frame_p3")
        self.assertEqual(res3.state, "ROUNDABOUT")
        self.assertEqual(res3.confidence, 0.81)

    def test_second_pass_refiner_standalone(self):
        mock_pb = MagicMock()
        refiner = SecondPassRefiner(
            second_pass_config={
                "enabled": True,
                "state_candidates": {"INTERSECTION": ["INTERSECTION", "ROUNDABOUT"]}
            },
            prompt_builder=mock_pb,
            valid_states=["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]
        )

        self.assertTrue(refiner.should_refine("INTERSECTION"))
        self.assertFalse(refiner.should_refine("PARKING"))
        self.assertEqual(refiner.get_candidate_states("INTERSECTION"), ["INTERSECTION", "ROUNDABOUT"])

        # Refinement resolves to valid candidate
        final_st, final_conf = refiner.resolve_final_state("INTERSECTION", 0.6, "ROUNDABOUT", 0.9)
        self.assertEqual(final_st, "ROUNDABOUT")
        self.assertEqual(final_conf, 0.9)

        # Refinement fails / invalid -> keep pass 1
        final_st2, final_conf2 = refiner.resolve_final_state("INTERSECTION", 0.6, "ERROR", None)
        self.assertEqual(final_st2, "INTERSECTION")
        self.assertEqual(final_conf2, 0.6)

    @patch("src.core.prediction.predictor.Preprocessor")
    @patch("src.core.prediction.predictor.PromptBuilder")
    @patch("src.core.prediction.predictor.GeminiClient")
    def test_predict_with_yolo_detector_enabled(self, mock_gemini, mock_pb, mock_prep):
        mock_yolo = MagicMock()
        mock_yolo.detect.return_value = {"text": []}
        mock_yolo.detections_to_dicts.return_value = [
            {"class_name": "stop sign", "confidence": 0.95, "bbox_xyxy": [100, 200, 200, 350]}
        ]

        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"recommended_state": "INTERSECTION", "confidence": 0.95}'

        with patch.object(SemanticDrivingPredictor, "_initialize_llm", return_value=mock_llm):
            predictor = SemanticDrivingPredictor(config_path="config.yaml")
            predictor.yolo_detector = mock_yolo

            frame = np.zeros((384, 640, 3), dtype=np.uint8)
            state, latency = predictor.predict(frame, frame_id="test_frame_yolo")

            self.assertEqual(state, "INTERSECTION")
            self.assertIn("yolo_detections", predictor.last_predict_details)
            self.assertEqual(len(predictor.last_predict_details["yolo_detections"]), 1)

class TestBackendInitialization(unittest.TestCase):

    def test_backend_selection(self):
        backends = {
            "gemini": "GeminiClient",
            "ollama": "OllamaClient",
            "llama_cpp": "LlamaCppClient",
            "groq": "GroqClient",
            "opencode_zen": "OpenCodeZenClient",
        }

        for backend, client_class in backends.items():
            with self.subTest(backend=backend):
                predictor = SemanticDrivingPredictor.__new__(
                    SemanticDrivingPredictor
                )

                backend_config = {"model_name": "test-model"}

                predictor.config = {
                    "system": {"active_llm": backend},
                    "llm": {backend: backend_config},
                }

                with patch(
                    f"src.core.prediction.predictor.{client_class}"
                ) as mock_client:
                    result = predictor._initialize_llm()

                    mock_client.assert_called_once_with(backend_config)
                    self.assertIs(result, mock_client.return_value)


if __name__ == "__main__":
    unittest.main()
