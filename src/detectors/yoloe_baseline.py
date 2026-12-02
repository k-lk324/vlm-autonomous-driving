"""
yoloe_baseline.py

Rule-based decision tree baseline using YOLOE detections (bounding boxes, class labels, spatial positions, confidence scores)
without invoking any VLM. Calculates accuracy, precision, recall, F1 score, and confusion matrix.
"""

import os
import time
import json
import logging
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Dict, Any, List, Tuple, Optional

from src.core.config_schema import AppConfig
from src.detectors.yolo_detector import YoloDetector
from src.core.data_loader import DataLoader
from src.core.evaluator import Evaluator
from src.core.trigger_mapper import _spatial_tag

# Target driving state constants
STATE_ROUNDABOUT = "ROUNDABOUT"
STATE_PARKING = "PARKING"
STATE_INTERSECTION = "INTERSECTION"
STATE_NONE = "NONE"

# Target class trigger sets
ROUNDABOUT_TARGET_CLASSES = {"roundabout sign", "roundabout circle"}
PARKING_TARGET_CLASSES = {"parking sign", "parking space"}
INTERSECTION_TARGET_CLASSES = {"stop sign", "traffic light"}

# Execution & Spatial Threshold Constants
DEFAULT_CONFIDENCE_THRESHOLD = 0.3
MIN_PROXIMITY_Y_BOTTOM = 0.25
DEFAULT_FRAME_WIDTH = 640
DEFAULT_FRAME_HEIGHT = 384
MIN_BBOX_COORDINATES_COUNT = 4
MS_PER_SECOND = 1000.0
DECISION_LATENCY_PRECISION = 4
TOTAL_LATENCY_PRECISION = 2


class YoloDecisionTree:
    """
    Rule-based decision tree mapping raw YOLOE detections (bounding boxes, class labels, spatial positions) to a driving state.
    """
    def __init__(self, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD):
        self.confidence_threshold = confidence_threshold
        self.roundabout_classes = ROUNDABOUT_TARGET_CLASSES
        self.parking_classes = PARKING_TARGET_CLASSES
        self.intersection_classes = INTERSECTION_TARGET_CLASSES

    def compute_spatial_details(
        self, 
        bbox_xyxy: List[float], 
        frame_w: int = DEFAULT_FRAME_WIDTH, 
        frame_h: int = DEFAULT_FRAME_HEIGHT
    ) -> Dict[str, Any]:
        """Derive spatial features (center offset, depth/bottom ratio, spatial tag) from bounding box."""
        if not bbox_xyxy or len(bbox_xyxy) < MIN_BBOX_COORDINATES_COUNT:
            return {"spatial_tag": "unknown", "y_bottom": 0.0, "is_valid": False}

        tag = _spatial_tag(bbox_xyxy, frame_w, frame_h)
        y_bottom = bbox_xyxy[3] / frame_h if frame_h > 0 else 0.0
        is_approaching = y_bottom >= MIN_PROXIMITY_Y_BOTTOM or "close" in tag
        
        return {
            "spatial_tag": tag,
            "y_bottom": y_bottom,
            "is_approaching": is_approaching,
            "is_valid": True
        }

    def predict(
        self, 
        detections: List[Dict[str, Any]], 
        frame_width: int = DEFAULT_FRAME_WIDTH, 
        frame_height: int = DEFAULT_FRAME_HEIGHT
    ) -> Tuple[str, float]:
        """
        Evaluates detections against decision rules in strict priority order using:
        - Bounding Box coordinates
        - Class labels
        - Confidence thresholding
        - Spatial positioning (e.g. left/center/right, close/far)
        
        Returns (predicted_state, decision_latency_ms).
        """
        start_time = time.perf_counter()
        
        # Filter detections by confidence threshold and compute spatial positioning details
        enriched_dets = []
        for d in detections:
            conf = d.get("confidence", 0.0)
            if conf >= self.confidence_threshold:
                bbox = d.get("bbox_xyxy", [])
                spatial_info = self.compute_spatial_details(bbox, frame_width, frame_height)
                enriched_dets.append({
                    "class_name": d.get("class_name", "").lower(),
                    "confidence": conf,
                    "bbox_xyxy": bbox,
                    "spatial_tag": spatial_info["spatial_tag"],
                    "y_bottom": spatial_info["y_bottom"],
                    "is_approaching": spatial_info["is_approaching"]
                })

        # Rule Priority Hierarchy with Spatial Position Filtering
        # Step 1: Filter detections in the mid-ground / approaching area (y_bottom >= 0.25)
        approaching_dets = [d for d in enriched_dets if d["is_approaching"]]
        candidate_dets = approaching_dets if approaching_dets else enriched_dets

        # Step 2: Apply State Trigger Rules based on Spatial Position & Class
        roundabout_dets = [d for d in candidate_dets if d["class_name"] in self.roundabout_classes]
        parking_dets = [d for d in candidate_dets if d["class_name"] in self.parking_classes]
        intersection_dets = [d for d in candidate_dets if d["class_name"] in self.intersection_classes]

        if roundabout_dets:
            state = STATE_ROUNDABOUT
        elif parking_dets:
            state = STATE_PARKING
        elif intersection_dets:
            state = STATE_INTERSECTION
        else:
            state = STATE_NONE

        decision_latency_ms = round((time.perf_counter() - start_time) * MS_PER_SECOND, DECISION_LATENCY_PRECISION)
        return state, decision_latency_ms


class YoloBaselinePipeline:
    """
    Full pipeline wrapper that runs YOLOE detector and Decision Tree rule classifier.
    """
    def __init__(self, config: Dict[str, Any]):
        self.logger = logging.getLogger(__name__)
        yolo_cfg = config.get('yolo', {})
        
        yolo_cfg['enabled'] = True
        self.yolo_detector = YoloDetector(yolo_cfg)
        
        conf_thresh = yolo_cfg.get('confidence_threshold', DEFAULT_CONFIDENCE_THRESHOLD)
        self.decision_tree = YoloDecisionTree(confidence_threshold=conf_thresh)

    def predict(self, frame: np.ndarray, frame_id: str = "live_feed") -> Tuple[str, float]:
        start_time = time.perf_counter()
        
        h, w = frame.shape[:2] if frame is not None else (DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH)
        
        # Run YOLOE detection
        results = self.yolo_detector.detect(frame)
        detection_dicts = self.yolo_detector.detections_to_dicts(results)
        
        # Apply decision tree with spatial dimensions
        state, _ = self.decision_tree.predict(detection_dicts, frame_width=w, frame_height=h)
        
        total_latency_ms = round((time.perf_counter() - start_time) * MS_PER_SECOND, TOTAL_LATENCY_PRECISION)
        return state, total_latency_ms


def run_yoloe_baseline_evaluation(
    config_path: str = "config.yaml", 
    run_dir: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Executes the YOLOE baseline over the evaluation dataset and outputs performance metrics.
    """
    logger = logging.getLogger("YoloBaselineRunner")
    app_config = AppConfig.from_yaml(config_path, overrides=overrides)
    config_dict = app_config.to_dict()

    if run_dir is None:
        if app_config.paths.results_dir:
            run_dir = app_config.paths.results_dir
        else:
            run_dir = os.path.join(app_config.paths.runs_dir, "exp_4_1_6_yoloe_baseline")

    os.makedirs(run_dir, exist_ok=True)
    
    pipeline = YoloBaselinePipeline(config_dict)
    data_loader = DataLoader(config_path=config_path)
    dataset = data_loader.load_data()
    
    predictions = []
    logger.info(f"Running YOLOE Baseline Evaluation on {len(dataset)} frames...")
    
    for image_path, frame_name, ground_truth in tqdm(dataset, desc="Evaluating YOLOE Baseline", unit="frame"):
        frame = cv2.imread(image_path)
        if frame is None:
            logger.warning(f"Could not read image at: {image_path}")
            continue

        state, latency_ms = pipeline.predict(frame, frame_id=frame_name)
        
        predictions.append({
            "frame_name": frame_name,
            "prediction": state,
            "ground_truth": ground_truth,
            "latency_ms": latency_ms
        })

    evaluator = Evaluator(run_dir)
    evaluator.generate_report(predictions)
    
    metrics_file = os.path.join(run_dir, "metrics.txt")
    report = {}
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            report = json.load(f)

    logger.info(f"YOLOE Baseline evaluation finished. Results saved to: {run_dir}")
    return report


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    parser = argparse.ArgumentParser(description="Run YOLOE-Only Baseline Evaluation")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-dir", type=str, default=None, help="Output directory for results")
    args = parser.parse_args()

    run_yoloe_baseline_evaluation(config_path=args.config, run_dir=args.run_dir)
