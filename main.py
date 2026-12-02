"""
main.py

The entry point for the Semantic Driving pipeline. 
Handles batch evaluation of a folder of images against ground truth labels.
Supports resuming interrupted runs (--resume <run_dir>) and starting from specific frames (--start-frame).
"""
import faulthandler
faulthandler.enable()
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.7"
import datetime
import logging
import shutil
import argparse
import json
from tqdm import tqdm
import cv2
import time

from src.core.predictor import SemanticDrivingPredictor
from src.core.data_loader import DataLoader
from src.core.evaluator import Evaluator


def parse_args():
    parser = argparse.ArgumentParser(description="Semantic Driving Pipeline Batch Evaluator")
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to an incomplete run directory to resume (e.g. 'runs/run_20260803_1950')"
    )
    parser.add_argument(
        "--start-frame",
        type=str,
        help="Frame name to start/resume from (e.g. '20250624_080902_454_color.jpg')"
    )
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    logger = logging.getLogger(__name__)
    args = parse_args()

    # Initialize Core Components
    predictor = SemanticDrivingPredictor(config_path="config.yaml")
    data_loader = DataLoader(config_path="config.yaml")

    # Set up run directory
    if args.resume:
        run_dir = args.resume
        if not os.path.exists(run_dir):
            logger.error(f"Resume directory not found: {run_dir}")
            return
        logger.info(f"Resuming existing run directory: {run_dir}")
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        run_dir = os.path.join("runs", f"run_{timestamp}")
        os.makedirs(run_dir, exist_ok=True)
        shutil.copy("config.yaml", os.path.join(run_dir, "config_backup.yaml"))
        logger.info(f"Created new run directory: {run_dir}")

    # Load existing predictions if resuming
    predictions = []
    completed_frames = set()
    pred_json_path = os.path.join(run_dir, "predictions.json")
    if os.path.exists(pred_json_path):
        try:
            with open(pred_json_path, 'r', encoding='utf-8') as f:
                predictions = json.load(f)
                completed_frames = {p['frame_name'] for p in predictions if p.get('prediction') != 'ERROR'}
            logger.info(f"Loaded {len(predictions)} existing records ({len(completed_frames)} valid completed frames).")
        except Exception as e:
            logger.warning(f"Could not load existing predictions.json from {run_dir}: {e}")

    # Load dataset
    dataset = data_loader.load_data()  # List of (image_path, frame_name, ground_truth)
    evaluator = Evaluator(run_dir)

    # Determine start index if --start-frame is provided
    start_processing = True
    if args.start_frame:
        start_processing = False
        logger.info(f"Seeking start frame: {args.start_frame}")

    processed_count = 0
    for image_path, frame_name, ground_truth in tqdm(dataset, desc="Predicting frames"):
        if not start_processing:
            if frame_name == args.start_frame:
                start_processing = True
                logger.info(f"Found start frame '{frame_name}'. Resuming evaluation...")
            else:
                continue

        # Skip already completed frames when resuming
        if frame_name in completed_frames:
            continue

        # Load image with OpenCV
        frame = cv2.imread(image_path)
        if frame is None:
            logger.warning(f"Could not load image: {image_path}")
            continue

        # Get prediction
        state, latency_ms = predictor.predict(frame, frame_id=frame_name)
        details = predictor.last_predict_details

        # Store for evaluation
        pred_record = {
            "frame_name": frame_name,
            "prediction": state,
            "confidence": details.get("confidence"),
            "pass1_prediction": details.get("pass1_prediction"),
            "pass1_confidence": details.get("pass1_confidence"),
            "pass2_prediction": details.get("pass2_prediction"),
            "pass2_confidence": details.get("pass2_confidence"),
            "pass2_triggered": details.get("pass2_triggered", False),
            "ground_truth": ground_truth,
            "latency_ms": latency_ms,
            "error_type": details.get("error_type"),
            "error_message": details.get("error_message")
        }

        # Update or append
        existing_idx = next((i for i, p in enumerate(predictions) if p['frame_name'] == frame_name), None)
        if existing_idx is not None:
            predictions[existing_idx] = pred_record
        else:
            predictions.append(pred_record)

        completed_frames.add(frame_name)
        processed_count += 1

        # Periodically save checkpoint report to disk every 10 frames
        if processed_count % 10 == 0:
            evaluator.generate_report(predictions)

        time.sleep(0.1)

    # Final Evaluation & Report Generation
    evaluator.generate_report(predictions)
    logger.info(f"Batch evaluation complete. Processed {processed_count} new frame(s). Report saved to {run_dir}")


if __name__ == "__main__":
    main()