import unittest
from unittest.mock import MagicMock, patch
import numpy as np

# Patch YOLOE import so it doesn't load/download real model weights in the test
with patch('ultralytics.YOLOE') as mock_yoloe:
    from src.detectors.yolo_detector import YoloDetector

class TestYoloDetector(unittest.TestCase):
    @patch('src.detectors.yolo_detector.YOLOE')
    def test_init_and_detect(self, mock_yoloe_class):
        mock_model_instance = MagicMock()
        mock_yoloe_class.return_value = mock_model_instance
        
        config = {
            "model_path": "dummy-yoloe.pt",
            "confidence_threshold": 0.6,
            "target_classes": ["person", "car"]
        }
        
        detector = YoloDetector(config)
        mock_yoloe_class.assert_called_once_with("dummy-yoloe.pt")
        mock_model_instance.set_classes.assert_any_call(["person", "car"])
        self.assertEqual(detector.global_threshold, 0.6)
        self.assertEqual(detector.text_threshold, 0.6)
        self.assertEqual(detector.text_classes, ["person", "car"])
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Test detection with explicit custom classes
        results = detector.detect(frame, custom_classes=["person", "car"])
        mock_model_instance.set_classes.assert_called_with(["person", "car"])
        mock_model_instance.predict.assert_called_with(frame, conf=0.6)
        self.assertIn("text", results)
        
        # Test detection defaulting to target_classes
        results = detector.detect(frame)
        mock_model_instance.predict.assert_called_with(frame, conf=0.6)
        self.assertIn("text", results)

    def test_format_to_text(self):
        # Setup mock results structure matching ultralytics output
        mock_box1 = MagicMock()
        mock_box1.cls = 0
        mock_box1.conf = 0.85
        
        mock_box2 = MagicMock()
        mock_box2.cls = 2
        mock_box2.conf = 0.92
        
        mock_result = MagicMock()
        mock_result.boxes = [mock_box1, mock_box2]
        mock_result.names = {0: "person", 2: "car"}
        
        # Patch src.detectors.yolo_detector.YOLOE so instantiation doesn't load real weights
        with patch('src.detectors.yolo_detector.YOLOE'):
            detector = YoloDetector({"model_path": "dummy-yoloe.pt", "confidence_threshold": 0.5})
            
        text = detector.format_to_text({"text": [mock_result]})
        self.assertEqual(text, "person (conf: 0.85), car (conf: 0.92)")

    def test_format_to_text_empty(self):
        with patch('src.detectors.yolo_detector.YOLOE'):
            detector = YoloDetector({"model_path": "dummy-yoloe.pt", "confidence_threshold": 0.5})
            
        text = detector.format_to_text({})
        self.assertEqual(text, "")

    @patch('src.detectors.yolo_detector.YOLOE')
    def test_visual_and_text_prompting(self, mock_yoloe_class):
        mock_model_instance = MagicMock()
        mock_yoloe_class.return_value = mock_model_instance
        
        config = {
            "model_path": "dummy-yoloe.pt",
            "confidence_threshold": 0.4,
            "text_prompt": {
                "enabled": True,
                "confidence_threshold": 0.35,
                "target_classes": ["person"]
            },
            "visual_prompt": {
                "enabled": True,
                "confidence_threshold": 0.55,
                "refer_image": "ref.jpg",
                "objects": [
                    {"name": "stop sign", "bbox": [10, 20, 30, 40]}
                ]
            }
        }
        
        with patch('ultralytics.models.yolo.yoloe.YOLOEVPSegPredictor', 'dummy-predictor'):
            detector = YoloDetector(config)
            self.assertTrue(detector.text_enabled)
            self.assertTrue(detector.visual_enabled)
            self.assertEqual(detector.text_threshold, 0.35)
            self.assertEqual(detector.visual_threshold, 0.55)
            self.assertEqual(detector.text_classes, ["person"])
            self.assertEqual(detector.refer_image, "ref.jpg")
            
            # Check visual_prompts arrays
            np.testing.assert_array_equal(detector.visual_prompts["bboxes"], np.array([[10, 20, 30, 40]]))
            np.testing.assert_array_equal(detector.visual_prompts["cls"], np.array([0]))
            
            # Mock results
            mock_text_box = MagicMock()
            mock_text_box.cls = 0
            mock_text_box.conf = 0.85
            
            mock_text_result = MagicMock()
            mock_text_result.boxes = [mock_text_box]
            mock_text_result.names = {0: "person"}
            
            mock_vis_box = MagicMock()
            mock_vis_box.cls = 0
            mock_vis_box.conf = 0.95
            mock_vis_box.xyxy = np.array([[12, 22, 32, 42]])
            
            mock_vis_result = MagicMock()
            mock_vis_result.boxes = [mock_vis_box]
            
            def mock_predict(*args, **kwargs):
                if "predictor" in kwargs:
                    return [mock_vis_result]
                else:
                    return [mock_text_result]
            mock_model_instance.predict.side_effect = mock_predict
            
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            results = detector.detect(frame)
            
            self.assertIn("text", results)
            self.assertIn("visual", results)
            
            # Check combined detections list
            dicts = detector.detections_to_dicts(results)
            self.assertEqual(len(dicts), 2)
            self.assertEqual(dicts[0]["class_name"], "person")
            self.assertEqual(dicts[0]["confidence"], 0.85)
            self.assertEqual(dicts[1]["class_name"], "stop sign")
            self.assertEqual(dicts[1]["confidence"], 0.95)
            
            # Check call arguments
            self.assertEqual(mock_model_instance.predict.call_count, 2)
            call_text = mock_model_instance.predict.call_args_list[0]
            self.assertEqual(call_text[1]["conf"], 0.35)
            call_vis = mock_model_instance.predict.call_args_list[1]
            self.assertEqual(call_vis[1]["conf"], 0.55)
            
            # Check format to text
            text = detector.format_to_text(results)
            self.assertEqual(text, "person (conf: 0.85), stop sign (conf: 0.95)")

    @patch('src.detectors.yolo_detector.YOLOE')
    def test_zero_shot_vocab_only_no_ref_images(self, mock_yoloe_class):
        mock_model_instance = MagicMock()
        mock_yoloe_class.return_value = mock_model_instance

        config = {
            "model_path": "dummy-yoloe.pt",
            "confidence_threshold": 0.3,
            "text_prompt": {
                "enabled": True,
                "confidence_threshold": 0.3,
                "target_classes": ["stop sign", "traffic light", "parking sign", "roundabout sign"]
            },
            "visual_prompt": {
                "enabled": False
            }
        }

        detector = YoloDetector(config)
        self.assertTrue(detector.text_enabled)
        self.assertFalse(detector.visual_enabled)
        self.assertEqual(detector.text_classes, ["stop sign", "traffic light", "parking sign", "roundabout sign"])
        self.assertEqual(len(detector.visual_targets), 0)
        mock_model_instance.set_classes.assert_called_with(
            ["stop sign", "traffic light", "parking sign", "roundabout sign"]
        )

if __name__ == '__main__':
    unittest.main()
