"""
scripts/test_llm_clients.py

Utility script to test LLM clients (such as Groq and OpenCode Zen) on sample dataset frames.
Displays:
1. Visual inspection of preprocessed images sent to the LLM (OpenCV window and saved disk previews).
2. Exact prompt sent to the LLM (including Image Layout and YOLO context if present).
3. Exact raw response received from the LLM.
4. Parsed final state prediction.
5. Execution latency in milliseconds.
"""

import os
import sys
import time
import argparse
import logging
import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core.predictor import SemanticDrivingPredictor
from src.core.data_loader import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run LLM client predictions on a few frames and display full visual inputs, text prompts, outputs, and latencies."
    )
    parser.add_argument(
        "-n", "--num-frames",
        type=int,
        default=3,
        help="Number of dataset frames to run (default: 3)"
    )
    parser.add_argument(
        "-l", "--llms",
        nargs="+",
        default=["groq", "opencode_zen"],
        help="LLM client(s) to test: groq, opencode_zen, gemini, ollama, llama_cpp, active, or all (default: groq opencode_zen)"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--show-images",
        action="store_true",
        default=True,
        help="Display OpenCV window showing exact images being sent (default: True)"
    )
    parser.add_argument(
        "--no-show-images",
        action="store_false",
        dest="show_images",
        help="Disable OpenCV GUI image pop-up window"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="logs/inspected_inputs",
        help="Directory to save preview images of sent inputs (default: logs/inspected_inputs)"
    )
    parser.add_argument(
        "--display-time-ms",
        type=int,
        default=2000,
        help="OpenCV window display duration in milliseconds (0 for press key to continue, default: 2000ms)"
    )
    return parser.parse_args()


def resolve_llm_list(requested_llms, config):
    all_available = ["gemini", "ollama", "llama_cpp", "groq", "opencode_zen"]
    resolved = []
    
    for item in requested_llms:
        item_lower = item.lower()
        if item_lower == "all":
            resolved.extend(all_available)
        elif item_lower == "active":
            resolved.append(config.get("system", {}).get("active_llm", "gemini"))
        elif item_lower in all_available:
            resolved.append(item_lower)
        else:
            print(f"Warning: Unknown LLM client '{item}' specified. Supported choices: {all_available}")

    dedup = []
    for item in resolved:
        if item not in dedup:
            dedup.append(item)
    return dedup if dedup else ["groq", "opencode_zen"]


def visualize_and_save_images(processed_images, frame_name, llm_name, show_gui=True, save_dir="logs/inspected_inputs", display_time_ms=2000):
    """
    Saves and displays OpenCV windows for all preprocessed image chunks sent to the LLM.
    """
    os.makedirs(save_dir, exist_ok=True)
    saved_paths = []

    for i, img in enumerate(processed_images, 1):
        clean_frame_stem = os.path.splitext(os.path.basename(frame_name))[0]
        out_filename = f"{clean_frame_stem}_{llm_name}_input_{i}.jpg"
        out_path = os.path.join(save_dir, out_filename)
        cv2.imwrite(out_path, img)
        saved_paths.append(out_path)

        # Show GUI window if requested
        if show_gui:
            win_title = f"Sent to {llm_name.upper()} | Frame: {frame_name} | Chunk {i}/{len(processed_images)} ({img.shape[1]}x{img.shape[0]})"
            try:
                cv2.imshow(win_title, img)
                cv2.waitKey(display_time_ms)
                cv2.destroyWindow(win_title)
            except Exception as e:
                # Handle headless GUI environments gracefully
                print(f" [GUI Note] Could not open OpenCV window ({e}). Image saved to: {out_path}")

    return saved_paths


def test_frame_with_llm(predictor, llm_name, image_path, frame_name, ground_truth, show_gui=True, save_dir="logs/inspected_inputs", display_time_ms=2000):
    """
    Executes a single frame through a specific LLM client, capturing and printing exact prompt, raw output, and timing.
    """
    print("=" * 85)
    print(f" FRAME: {frame_name} | GT State: {ground_truth}")
    print(f" Path: {image_path}")
    print(f" LLM CLIENT: {llm_name.upper()}")

    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f" [ERROR] Failed to load image: {image_path}\n")
        return

    # Check for bottom crop
    crop_pct = predictor.config['preprocessing'].get("crop_bottom_percentage", 0)
    if crop_pct > 0:
        h = frame.shape[0]
        crop_h = int(h * (1 - crop_pct / 100))
        frame = frame[0:crop_h, :]

    # 1. Preprocess & 2. YOLO
    processed_images = predictor.preprocessor.process(frame)

    # VISUAL INSPECTION
    saved_paths = visualize_and_save_images(
        processed_images,
        frame_name,
        llm_name,
        show_gui=show_gui,
        save_dir=save_dir,
        display_time_ms=display_time_ms
    )

    yolo_text_context = ""
    if predictor.yolo_detector:
        detections = predictor.yolo_detector.detect(frame)
        detection_dicts = predictor.yolo_detector.detections_to_dicts(detections)
        h, w = frame.shape[:2]
        from src.core.trigger_mapper import map_detections_to_triggers
        yolo_text_context = map_detections_to_triggers(
            detection_dicts,
            frame_width=w,
            frame_height=h,
        )

    # 3. Prompt Construction
    final_prompt = predictor.prompt_builder.build(
        yolo_context=yolo_text_context,
        use_yolo_template=bool(predictor.yolo_detector),
        preprocessing_config=predictor.config.get('preprocessing')
    )

    print("-" * 85)
    print("[1. SENT PROMPT]")
    print(final_prompt.strip())
    print("-" * 85)
    print(f"[2. INPUT IMAGES VISUALIZATION]")
    print(f" Count: {len(processed_images)} image chunk(s) sent.")
    for sp in saved_paths:
        print(f"  -> Saved preview file: {sp}")
    print("-" * 85)

    # 4. LLM Call & Latency measurement (excluding rate-limit pacing / backoff retry sleep)
    if hasattr(predictor.llm_client, "last_sleep_seconds"):
        predictor.llm_client.last_sleep_seconds = 0.0

    start_time = time.perf_counter()
    raw_response = ""
    error_msg = None
    try:
        raw_response = predictor.llm_client.generate(
            prompt=final_prompt,
            images=processed_images
        )
    except Exception as e:
        error_msg = str(e)

    end_time = time.perf_counter()
    total_elapsed = end_time - start_time
    sleep_duration = getattr(predictor.llm_client, "last_sleep_seconds", 0.0)
    net_latency = max(0.0, total_elapsed - sleep_duration)
    latency_ms = round(net_latency * 1000, 2)

    print("[3. RAW RESPONSE FROM LLM]")
    if error_msg:
        print(f" [ERROR / EXCEPTION RAISED]: {error_msg}")
        parsed_state = "ERROR"
    else:
        print(raw_response.strip())
        parsed_state, parsed_conf = predictor._parse_and_log_response(raw_response, frame_name, latency_ms)

    print("-" * 85)
    print("[4. RESULT SUMMARY]")
    print(f" Parsed Recommended State: {parsed_state}")
    print(f" Confidence Score         : {parsed_conf}")
    print(f" Execution Latency       : {latency_ms} ms ({latency_ms / 1000:.3f} s)")
    print("=" * 85 + "\n")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

    print("\n" + "#" * 85)
    print("#  SEMANTIC DRIVING - LLM CLIENT TEST & VISUAL INSPECTION SCRIPT")
    print("#" * 85 + "\n")

    # Load dataset
    data_loader = DataLoader(config_path=args.config)
    dataset = data_loader.load_data()
    if not dataset:
        print(f"Error: No data found using config path '{args.config}'.")
        sys.exit(1)

    frames_to_test = dataset[:args.num_frames]
    print(f"Loaded dataset: Testing top {len(frames_to_test)} frame(s) out of {len(dataset)} total available.")

    # Initialize predictor base
    predictor = SemanticDrivingPredictor(config_path=args.config)
    
    target_llms = resolve_llm_list(args.llms, predictor.config)
    print(f"Target LLM client(s): {', '.join([llm.upper() for llm in target_llms])}")
    print(f"OpenCV GUI Pop-up: {'ENABLED' if args.show_images else 'DISABLED'}")
    print(f"Preview Save Directory: {args.save_dir}\n")

    for llm_name in target_llms:
        print(f"\n>>>> SWITCHING ACTIVE LLM TO: {llm_name.upper()} <<<<")
        predictor.config['system']['active_llm'] = llm_name
        try:
            predictor.llm_client = predictor._initialize_llm()
        except Exception as e:
            print(f"Failed to initialize client '{llm_name}': {e}")
            continue

        for idx, (image_path, frame_name, ground_truth) in enumerate(frames_to_test, 1):
            print(f"--- Processing Frame {idx}/{len(frames_to_test)} for {llm_name.upper()} ---")
            test_frame_with_llm(
                predictor,
                llm_name,
                image_path,
                frame_name,
                ground_truth,
                show_gui=args.show_images,
                save_dir=args.save_dir,
                display_time_ms=args.display_time_ms
            )

    print(f"\nVerification complete! Preview images saved in '{args.save_dir}/'.\n")


if __name__ == "__main__":
    main()
