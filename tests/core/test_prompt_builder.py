import os
import unittest
import tempfile
import shutil
from src.core.prompt_builder import PromptBuilder

class TestPromptBuilder(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for prompt templates
        self.test_dir = tempfile.mkdtemp()
        self.base_prompt_path = os.path.join(self.test_dir, "base_prompt.txt")
        
        with open(self.base_prompt_path, "w", encoding="utf-8") as f:
            f.write("Base template content.\n{image_layout}\nEnd of template.")
            
        self.paths_config = {
            "base_prompt": self.base_prompt_path
        }
        self.builder = PromptBuilder(self.paths_config)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_build_basic_prompt(self):
        prompt = self.builder.build()
        self.assertIn("Base template content.", prompt)
        self.assertIn("End of template.", prompt)

    def test_build_image_layout_stitched(self):
        prep_cfg = {
            "include_raw": True,
            "include_saliency": True,
            "include_cropped": True,
            "stitch_frames": True
        }
        prompt = self.builder.build(preprocessing_config=prep_cfg)
        self.assertIn("IMAGE INPUT LAYOUT", prompt)
        self.assertIn("single stitched horizontal composite", prompt)
        self.assertIn("LEFT PANEL: Raw RGB camera view", prompt)
        self.assertIn("CENTER PANEL: Saliency / attention mask", prompt)
        self.assertIn("RIGHT PANEL: Zoomed center crop", prompt)

    def test_build_image_layout_separate_images(self):
        prep_cfg = {
            "include_raw": True,
            "include_saliency": True,
            "stitch_frames": False
        }
        prompt = self.builder.build(preprocessing_config=prep_cfg)
        self.assertIn("IMAGE INPUT LAYOUT", prompt)
        self.assertIn("2 separate preprocessed image inputs", prompt)
        self.assertIn("- Image 1: Raw RGB camera view", prompt)

    def test_build_with_yolo_context(self):
        yolo_ctx = "Detections:\n- stop sign (0.91, center-close)\n- car (0.75, right-far)"
        prompt = self.builder.build(yolo_context=yolo_ctx)
        self.assertIn("OBJECT DETECTIONS (YOLOE)", prompt)
        self.assertIn("stop sign (0.91, center-close)", prompt)
        self.assertIn("car (0.75, right-far)", prompt)

    def test_build_refinement_prompt_with_yolo_context(self):
        yolo_ctx = "Detections:\n- roundabout sign (0.88, left-close)"
        prompt = self.builder.build_refinement_prompt(
            pass1_state="ROUNDABOUT",
            candidate_states=["ROUNDABOUT", "NONE"],
            yolo_context=yolo_ctx
        )
        self.assertIn("OBJECT DETECTIONS (YOLOE)", prompt)
        self.assertIn("roundabout sign (0.88, left-close)", prompt)
        self.assertIn("ROUNDABOUT", prompt)

    def test_missing_file_throws_error(self):
        bad_config = {"base_prompt": "non_existent_file.txt"}
        builder = PromptBuilder(bad_config)
        with self.assertRaises(FileNotFoundError):
            builder.build()

if __name__ == '__main__':
    unittest.main()
