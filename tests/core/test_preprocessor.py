import unittest
import numpy as np
from src.core.preprocessor import Preprocessor

class TestPreprocessor(unittest.TestCase):
    def test_preprocessor_basic_raw(self):
        config = {
            "target_size": [640, 640],
            "include_raw": True,
            "include_saliency": False,
            "include_cropped": False
        }
        preprocessor = Preprocessor(config)
        # Create a 100x100 dummy BGR image
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        outputs = preprocessor.process(frame)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].shape, (640, 640, 3))

    def test_preprocessor_saliency_and_crop(self):
        config = {
            "target_size": [320, 240], # custom size
            "include_raw": True,
            "include_saliency": True,
            "include_cropped": True
        }
        preprocessor = Preprocessor(config)
        # Create a 100x100 dummy BGR image with some content
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:60, 40:60] = 255
        
        outputs = preprocessor.process(frame)
        # We expect raw, saliency masked, and cropped outputs
        self.assertEqual(len(outputs), 3)
        for out in outputs:
            # OpenCV shape is (height, width, channels)
            # config target_size is [width, height], so [320, 240] gives shape (240, 320, 3)
            self.assertEqual(out.shape, (240, 320, 3))

    def test_preprocessor_hyperparameters(self):
        config = {
            "target_size": 200,
            "include_raw": False,
            "include_saliency": True,
            "include_cropped": True,
            "saliency_gamma": 0.5,
            "saliency_floor": 0.2,
            "crop_size_ratio": 0.6
        }
        preprocessor = Preprocessor(config)
        self.assertEqual(preprocessor.saliency_gamma, 0.5)
        self.assertEqual(preprocessor.saliency_floor, 0.2)
        self.assertEqual(preprocessor.crop_size_ratio, 0.6)
        
        frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        outputs = preprocessor.process(frame)
        self.assertEqual(len(outputs), 2) # Saliency + Cropped
        # Min value in saliency output should satisfy floor requirement
        self.assertTrue(np.all(outputs[0] >= int(128 * 0.2 * 0.95)))

    def test_preprocessor_stitching_aspect_ratio_preservation(self):
        # Non-square frame (e.g. 650x1280) with integer target_size (e.g. 448)
        config = {
            "target_size": 448,
            "include_raw": True,
            "include_saliency": True,
            "include_cropped": True,
            "stitch_frames": True
        }
        preprocessor = Preprocessor(config)
        frame = np.zeros((650, 1280, 3), dtype=np.uint8)
        frame[200:450, 400:880] = 200

        outputs = preprocessor.process(frame)
        self.assertEqual(len(outputs), 1)
        
        # Expected aspect-ratio resized dimensions:
        # new_w = 448, new_h = int(650 * 448 / 1280) = 227 or 228
        expected_h = int(650 * 448 / 1280)
        expected_w = 448 * 3
        self.assertEqual(outputs[0].shape, (expected_h, expected_w, 3))

        # Test with raw + cropped only
        config_raw_crop = {
            "target_size": 448,
            "include_raw": True,
            "include_saliency": False,
            "include_cropped": True,
            "stitch_frames": True
        }
        preprocessor_raw_crop = Preprocessor(config_raw_crop)
        outputs_raw_crop = preprocessor_raw_crop.process(frame)
        self.assertEqual(len(outputs_raw_crop), 1)
        self.assertEqual(outputs_raw_crop[0].shape, (expected_h, 448 * 2, 3))

if __name__ == '__main__':
    unittest.main()
