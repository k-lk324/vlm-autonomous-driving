import unittest
from src.core.trigger_mapper import map_detections_to_triggers

FRAME_W, FRAME_H = 640, 640


class TestTriggerMapper(unittest.TestCase):
    def test_detections_with_spatial(self):
        detections = [
            {"class_name": "stop sign", "confidence": 0.92, "bbox_xyxy": [280, 100, 360, 200]},
            {"class_name": "traffic light", "confidence": 0.85, "bbox_xyxy": [50, 80, 120, 180]},
        ]
        result = map_detections_to_triggers(detections, FRAME_W, FRAME_H)
        self.assertIn("Detections:", result)
        self.assertIn("- stop sign (0.92, center-close)", result)
        self.assertIn("- traffic light (0.85, left-far)", result)

    def test_empty_detections(self):
        result = map_detections_to_triggers([], FRAME_W, FRAME_H)
        self.assertEqual(result, "")

    def test_spatial_close_vs_far(self):
        # Object at bottom of frame = close
        det_close = [{"class_name": "stop sign", "confidence": 0.9, "bbox_xyxy": [300, 500, 340, 600]}]
        result = map_detections_to_triggers(det_close, FRAME_W, FRAME_H)
        self.assertIn("center-close", result)

        # Object at top of frame = far
        det_far = [{"class_name": "stop sign", "confidence": 0.9, "bbox_xyxy": [300, 50, 340, 150]}]
        result = map_detections_to_triggers(det_far, FRAME_W, FRAME_H)
        self.assertIn("center-far", result)


if __name__ == "__main__":
    unittest.main()
