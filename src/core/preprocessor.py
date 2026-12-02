import cv2
import numpy as np
from typing import List

from src.core.utils import resize_image_aspect_ratio

class Preprocessor:
    """
    Multimodal frame preprocessing pipeline for Vision-Language Models (VLMs).

    Supports:
    1. Standard aspect-ratio preserving resizing.
    2. Soft Saliency Attenuation (Spectral Residual): Smoothly dims background clutter while keeping high-frequency visual features (lane lines, signs) illuminated.
    3. Center Region Cropping: Focuses high pixel density on the middle ground.
    4. Multi-view Horizontal Frame Stitching.
    """
    def __init__(self, config):
        """
        Initializes the preprocessor with settings from config.yaml.

        Hyperparameters:
        - target_size (int | Tuple[int, int]): Target bounding resolution for input resizing (default: 640).
        - include_raw (bool): Whether to include the unmodified RGB camera frame.
        - include_saliency (bool): Whether to include soft saliency-attenuated frame.
        - include_cropped (bool): Whether to include the center-cropped frame.
        - stitch_frames (bool): Whether to horizontally stitch multiple views into a single composite frame.
        - saliency_gamma (float): Exponential contrast factor for normalized saliency map (default: 0.7).
          Values < 1.0 lift mid-level features (faint lane markings) so they remain visible.
        - saliency_floor (float): Minimum brightness retention floor in [0, 1] (default: 0.1).
          Guarantees 10% minimum luminance to preserve road context and avoid artificial pitch-black voids.
        - crop_size_ratio (float): Fraction of frame dimensions to crop from the center (default: 0.5).
        """
        target_size_cfg = config.get("target_size", 640)
        if isinstance(target_size_cfg, list):
            self.target_size = tuple(target_size_cfg)
        elif isinstance(target_size_cfg, tuple):
            self.target_size = target_size_cfg
        else:
            self.target_size = int(target_size_cfg)
        self.include_raw = config.get("include_raw", True)
        self.include_saliency = config.get("include_saliency", False)
        self.include_cropped = config.get("include_cropped", False)
        self.stitch_frames = config.get("stitch_frames", False)
        
        # Saliency Hyperparameters
        self.saliency_gamma = float(config.get("saliency_gamma", 0.7))
        self.saliency_floor = float(config.get("saliency_floor", 0.1))

        # Cropping Hyperparameters
        self.crop_size_ratio = float(config.get("crop_size_ratio", 0.5))
        
        # Initialize the static spectral residual saliency detector
        self.saliency = cv2.saliency.StaticSaliencySpectralResidual_create()

    def process(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        Applies requested preprocessing steps and returns a list of processed image views.
        """
        processed_outputs = []
        
        # Standard Aspect-Ratio Preserving Resize
        resized_frame = resize_image_aspect_ratio(frame, self.target_size)
        
        if self.include_raw:
            processed_outputs.append(resized_frame)
            
        # Saliency Masking
        if self.include_saliency:
            success, saliency_map = self.saliency.computeSaliency(resized_frame)
            if success:
                # Min-max normalization with epsilon protection against division by zero
                sal_norm = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
                # Soft scaling: gamma curve lifts mid-saliency road markings, floor prevents pitch-black voids
                sal_norm = np.clip(sal_norm ** self.saliency_gamma, self.saliency_floor, 1.0)
                salient_image = (resized_frame.astype(np.float32) * sal_norm[:, :, np.newaxis]).astype(np.uint8)
                processed_outputs.append(salient_image)
                
        # Center Cropping (Optical zoom into the mid-ground)
        if self.include_cropped:
            h, w = resized_frame.shape[:2]
            crop_h = int(h * self.crop_size_ratio)
            crop_w = int(w * self.crop_size_ratio)
            start_y = (h - crop_h) // 2
            start_x = (w - crop_w) // 2
            cropped_frame = resized_frame[start_y:start_y+crop_h, start_x:start_x+crop_w]
            
            processed_outputs.append(cv2.resize(cropped_frame, (w, h), interpolation=cv2.INTER_AREA))
            
        # Horizontal Frame Stitching
        if self.stitch_frames and len(processed_outputs) > 1:
            stitched = np.hstack(processed_outputs)
            return [stitched]

        return processed_outputs