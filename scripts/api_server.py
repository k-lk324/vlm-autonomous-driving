"""
scripts/api_server.py

FastAPI HTTP server exposing SemanticDrivingPredictor over LAN for live multi-computer setup.
Car PC (VROOM-BFMC) sends camera frames via HTTP POST multipart/form-data.
"""

import os
import sys
import argparse
import time
import json
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core.predictor import SemanticDrivingPredictor

predictor: SemanticDrivingPredictor = None
LOG_DIR = os.getenv("API_LOG_DIR", "logs/live_runs")


def save_frame_and_log(image_bytes: bytes, frame_filename: str, log_data: dict, save_dir: str = "logs/live_runs"):
    """
    Background worker function to persist received frame image and prediction metadata asynchronously.
    """
    try:
        images_dir = os.path.join(save_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        img_path = os.path.join(images_dir, frame_filename)

        with open(img_path, "wb") as f:
            f.write(image_bytes)

        jsonl_path = os.path.join(save_dir, "live_predictions.jsonl")
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data) + "\n")
    except Exception as e:
        print(f"[API Background Task] Error logging frame {frame_filename}: {e}", file=sys.stderr)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    config_path = os.getenv("THESIS_CONFIG_PATH", "config.yaml")
    print(f"Initializing SemanticDrivingPredictor with config: {config_path}")
    predictor = SemanticDrivingPredictor(config_path=config_path)
    print("SemanticDrivingPredictor ready to serve predictions.")
    yield


app = FastAPI(
    title="Semantic Driving VLM Prediction API",
    description="HTTP API server hosting SemanticDrivingPredictor for remote VROOM-BFMC vehicle control.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Health check endpoint to verify server and predictor status."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    return {"status": "ok", "active_llm": predictor.config.get("system", {}).get("active_llm")}


@app.post("/predict")
async def predict_frame(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
):
    """
    Accepts an uploaded image file (JPEG/PNG), decodes OpenCV frame,
    runs SemanticDrivingPredictor, normalizes 'NONE' to 'LANE-KEEPING',
    and returns predicted state, reasoning output, and execution latency in ms.
    Asynchronously saves the input frame and prediction metadata via BackgroundTasks.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")

    try:
        # Dynamically switch model backend if requested (e.g. gemma vs gemini)
        if model:
            target_llm = "ollama" if model.lower() == "gemma" else model.lower()
            current_llm = predictor.config.get("system", {}).get("active_llm", "").lower()
            if target_llm in ("gemini", "ollama") and target_llm != current_llm:
                predictor.config["system"]["active_llm"] = target_llm
                predictor.llm_client = predictor._initialize_llm()

        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image encoding")

        now = datetime.now()
        timestamp_iso = now.isoformat()
        unix_timestamp = time.time()

        orig_filename = os.path.basename(file.filename) if file.filename else "remote_frame.jpg"
        clean_timestamp_prefix = now.strftime("%Y%m%d_%H%M%S_%f")
        saved_frame_filename = f"{clean_timestamp_prefix}_{orig_filename}"

        predicted_state, latency_ms = predictor.predict(frame=frame, frame_id=orig_filename)
        reasoning_details = getattr(predictor, "last_predict_details", {})

        # Normalize "NONE" to "LANE-KEEPING"
        if isinstance(predicted_state, str) and predicted_state.upper() == "NONE":
            predicted_state = "LANE-KEEPING"

        # Log entry for offline analysis and playback
        log_entry = {
            "timestamp": timestamp_iso,
            "unix_timestamp": unix_timestamp,
            "frame_filename": saved_frame_filename,
            "image_path": os.path.join("images", saved_frame_filename),
            "predicted_state": predicted_state,
            "recommended_state": predicted_state,
            "confidence": reasoning_details.get("confidence"),
            "latency_ms": latency_ms,
            "reasoning_output": reasoning_details,
            "active_llm": predictor.config.get("system", {}).get("active_llm")
        }

        # Schedule async saving after HTTP response is returned to Car PC
        background_tasks.add_task(
            save_frame_and_log,
            image_bytes=contents,
            frame_filename=saved_frame_filename,
            log_data=log_entry,
            save_dir=LOG_DIR
        )

        return JSONResponse(
            content={
                "predicted_state": predicted_state,
                "recommended_state": predicted_state,
                "reasoning_output": reasoning_details,
                "confidence": reasoning_details.get("confidence"),
                "latency_ms": latency_ms,
                "status": "SUCCESS",
                "timestamp": unix_timestamp,
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


def main():
    global LOG_DIR
    parser = argparse.ArgumentParser(description="Semantic Driving FastAPI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument("--log-dir", type=str, default=os.getenv("API_LOG_DIR", "logs/live_runs"), help="Directory to save images and live JSONL prediction logs (default: logs/live_runs)")
    args = parser.parse_args()

    LOG_DIR = args.log_dir
    os.environ["API_LOG_DIR"] = args.log_dir
    os.environ["THESIS_CONFIG_PATH"] = args.config
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

