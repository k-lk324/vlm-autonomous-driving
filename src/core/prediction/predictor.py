"""
src/core/prediction/predictor.py

Core orchestration module for the Semantic Driving pipeline.
Coordinates preprocessing, YOLO detection, prompt construction, LLM inference,
error diagnosis, response parsing, and multi-pass state refinement.
"""

import os
import time
import logging
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import yaml

from src.core.config_schema import AppConfig
from src.core.preprocessor import Preprocessor
from src.detectors.yolo_detector import YoloDetector
from src.core.trigger_mapper import map_detections_to_triggers
from src.core.prompt_builder import PromptBuilder
from src.core.exceptions import (
    NetworkError,
    RateLimitError,
    NetworkTimeoutError,
    ConnectionFailedError,
    ServerHTTPError,
    SchemaParseError,
    SchemaValidationError
)

from src.core.prediction.raw_logger import RawPredictionLogger
from src.core.prediction.parser import ResponseParser
from src.core.prediction.refiner import SecondPassRefiner

from src.llm.base_llm import BaseLLMClient
from src.llm.gemini_client import GeminiClient
from src.llm.ollama_client import OllamaClient
from src.llm.llama_cpp_client import LlamaCppClient
from src.llm.groq_client import GroqClient
from src.llm.opencode_zen_client import OpenCodeZenClient


class SemanticDrivingPredictor:
    """
    Orchestrates frame classification by coordinating preprocessing, vision detection,
    prompt assembly, language model inference, and multi-pass state refinement.
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initializes the Semantic Driving pipeline by loading and validating configuration
        and instantiating the necessary vision, LLM, parser, and logging components.

        Args:
            config_path (str): Path to the system configuration YAML file.
        """
        self.logger = logging.getLogger(__name__)
        self.app_config = AppConfig.from_yaml(config_path) if isinstance(config_path, str) and os.path.exists(config_path) else None
        self.config = self.app_config.to_dict() if self.app_config else self._load_config(config_path)
        
        # Check if YOLOE-only baseline mode is active
        self.is_yoloe_baseline = self.config.get('system', {}).get('active_llm') == "yoloe_baseline"
        if self.is_yoloe_baseline:
            from src.detectors.yoloe_baseline import YoloBaselinePipeline
            self.baseline_pipeline = YoloBaselinePipeline(self.config)
            self.valid_states = self.config['system']['valid_states']
            self.last_predict_details: Dict[str, Any] = {}
            return

        # Initialize vision preprocessor and optional YOLO detector
        self.preprocessor = Preprocessor(self.config['preprocessing'])
        
        self.yolo_detector = None
        if self.config['yolo'].get('enabled', False):
            self.yolo_detector = YoloDetector(self.config['yolo'])
            
        self.prompt_builder = PromptBuilder(self.config['paths'])
        
        # Initialize configured LLM client
        self.llm_client = self._initialize_llm()
        self.valid_states = self.config['system']['valid_states']
        
        # Initialize modular parser, refiner, and logger
        self.parser = ResponseParser(self.valid_states)
        self.refiner = SecondPassRefiner(
            second_pass_config=self.config.get('second_pass', {}),
            prompt_builder=self.prompt_builder,
            valid_states=self.valid_states
        )
        self.raw_logger = RawPredictionLogger(
            log_dir=self.config.get('paths', {}).get('logs_dir', 'logs/')
        )
        self.last_predict_details: Dict[str, Any] = {}

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Reads and parses raw YAML configuration."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _initialize_llm(self) -> BaseLLMClient:
        """Instantiates the configured LLM backend."""
        active_llm = self.config['system']['active_llm'].lower()
        
        if active_llm == "gemini":
            return GeminiClient(self.config['llm']['gemini'])
        elif active_llm == "ollama":
            return OllamaClient(self.config['llm']['ollama'])
        elif active_llm == "llama_cpp":
            return LlamaCppClient(self.config['llm']['llama_cpp'])
        elif active_llm == "groq":
            return GroqClient(self.config['llm']['groq'])
        elif active_llm == "opencode_zen":
            return OpenCodeZenClient(self.config['llm']['opencode_zen'])
        else:
            raise ValueError(f"Unsupported LLM specified in config: {active_llm}")

    def _reset_predict_details(self) -> None:
        """Resets state tracking details and error diagnostics for the current prediction pass."""
        self.last_predict_details = {
            "pass1_prediction": None,
            "pass1_confidence": None,
            "pass2_prediction": None,
            "pass2_confidence": None,
            "pass2_triggered": False,
            "confidence": None,
            "error_type": None,
            "error_message": None,
            "error_details": None
        }

    def _preprocess_frame(self, frame: np.ndarray) -> List[np.ndarray]:
        """Applies bottom vehicle hood cropping (if configured) and executes preprocessor transformations."""
        crop_pct = self.config['preprocessing'].get("crop_bottom_percentage", 0)
        if crop_pct > 0:
            h = frame.shape[0]
            crop_h = int(h * (1 - crop_pct / 100))
            frame = frame[0:crop_h, :]
        return self.preprocessor.process(frame)

    def _build_pass1_prompt(self, exp_cfg: Dict[str, Any], yolo_context: Optional[str] = None) -> str:
        """Constructs the initial system prompt based on active experiment settings."""
        prompt_ver = exp_cfg.get("prompt_version", "long")
        prompt_path = "prompts/short_prompt.txt" if prompt_ver == "short" else "prompts/long_prompt.txt"
        if not os.path.exists(prompt_path):
            prompt_path = self.config.get("paths", {}).get("base_prompt", "prompts/base_prompt.txt")

        return self.prompt_builder.build(
            preprocessing_config=self.config.get('preprocessing'),
            prompt_path=prompt_path,
            schema_mode=exp_cfg.get("schema_mode", "cot"),
            include_confidence=exp_cfg.get("include_confidence", True),
            yolo_context=yolo_context
        )

    def _run_llm_inference(self, prompt: str, images: List[np.ndarray]) -> Tuple[str, float]:
        """Executes a call to the LLM client and calculates net inference latency in milliseconds."""
        if hasattr(self.llm_client, "last_sleep_seconds"):
            self.llm_client.last_sleep_seconds = 0.0

        start_time = time.perf_counter()
        raw_response = self.llm_client.generate(prompt=prompt, images=images)
        end_time = time.perf_counter()

        total_elapsed = end_time - start_time
        sleep_duration = getattr(self.llm_client, "last_sleep_seconds", 0.0)
        net_latency = max(0.0, total_elapsed - sleep_duration)
        return raw_response, round(net_latency * 1000, 2)

    def _parse_and_log_response(self, raw_json_str: str, frame_id: str, latency_ms: float) -> Tuple[str, Optional[float]]:
        """Parses model response via ResponseParser and records to raw logger."""
        result = self.parser.parse(raw_json_str, frame_id)
        
        if result.error_type:
            self.last_predict_details["error_type"] = result.error_type
            self.last_predict_details["error_message"] = result.error_message

        self.raw_logger.log(
            frame_id=frame_id,
            latency_ms=latency_ms,
            final_state=result.state,
            confidence=result.confidence,
            raw_response=raw_json_str,
            error=result.error_log_label
        )
        return result.state, result.confidence

    def _run_second_pass_refinement(
        self, 
        pass1_state: str, 
        pass1_confidence: Optional[float],
        images: List[np.ndarray], 
        frame_id: str, 
        exp_cfg: Dict[str, Any],
        yolo_context: Optional[str] = None
    ) -> Tuple[str, Optional[float], float]:
        """Evaluates and executes second-pass refinement if triggered."""
        if not self.refiner.should_refine(pass1_state):
            return pass1_state, pass1_confidence, 0.0

        self.last_predict_details["pass2_triggered"] = True
        refinement_prompt = self.refiner.build_refinement_prompt(
            pass1_state=pass1_state,
            preprocessing_config=self.config.get('preprocessing'),
            schema_mode=exp_cfg.get("schema_mode", "cot"),
            include_confidence=exp_cfg.get("include_confidence", True),
            yolo_context=yolo_context
        )

        raw_response2, pass2_latency_ms = self._run_llm_inference(refinement_prompt, images)
        pass2_state, pass2_confidence = self._parse_and_log_response(raw_response2, f"{frame_id}_pass2", pass2_latency_ms)
        self.last_predict_details["pass2_prediction"] = pass2_state
        self.last_predict_details["pass2_confidence"] = pass2_confidence

        final_state, final_conf = self.refiner.resolve_final_state(
            pass1_state=pass1_state,
            pass1_confidence=pass1_confidence,
            pass2_state=pass2_state,
            pass2_confidence=pass2_confidence,
            frame_id=frame_id
        )
        return final_state, final_conf, pass2_latency_ms

    def predict(self, frame: np.ndarray, frame_id: str = "live_feed") -> Tuple[str, float]:
        """
        Main predictor lifecycle for a single input frame.
        Orchestrates image preprocessing, optional YOLO detection, Pass 1 LLM inference, and optional Pass 2 refinement.

        Args:
            frame (np.ndarray): Input OpenCV image frame.
            frame_id (str): Identifier for current frame (defaults to "live_feed").

        Returns:
            Tuple[str, float]: Final predicted state string and total execution latency in milliseconds.
        """
        try:
            self._reset_predict_details()

            if self.is_yoloe_baseline:
                state, latency = self.baseline_pipeline.predict(frame, frame_id)
                self.last_predict_details["pass1_prediction"] = state
                self.last_predict_details["confidence"] = None
                return state, latency

            # Preprocess input frame
            processed_images = self._preprocess_frame(frame)
            exp_cfg = self.config.get("experiment", {})

            # Run YOLO detector if enabled
            yolo_context = ""
            yolo_latency_ms = 0.0
            if self.yolo_detector is not None:
                yolo_start = time.perf_counter()
                results = self.yolo_detector.detect(frame)
                detection_dicts = self.yolo_detector.detections_to_dicts(results)
                h, w = frame.shape[:2] if frame is not None else (384, 640)
                yolo_context = map_detections_to_triggers(detection_dicts, frame_width=w, frame_height=h)
                yolo_latency_ms = round((time.perf_counter() - yolo_start) * 1000, 2)
                self.last_predict_details["yolo_detections"] = detection_dicts

            # Initial VLM inference pass
            final_prompt = self._build_pass1_prompt(exp_cfg, yolo_context=yolo_context)
            raw_response, pass1_latency_ms = self._run_llm_inference(final_prompt, processed_images)
            pass1_state, pass1_confidence = self._parse_and_log_response(raw_response, frame_id, pass1_latency_ms)
            self.last_predict_details["pass1_prediction"] = pass1_state
            self.last_predict_details["pass1_confidence"] = pass1_confidence
            self.last_predict_details["confidence"] = pass1_confidence

            # Optional second-pass refinement
            final_state, final_confidence, pass2_latency_ms = self._run_second_pass_refinement(
                pass1_state, pass1_confidence, processed_images, frame_id, exp_cfg, yolo_context=yolo_context
            )
            self.last_predict_details["confidence"] = final_confidence

            total_latency_ms = round(yolo_latency_ms + pass1_latency_ms + pass2_latency_ms, 2)
            return final_state, total_latency_ms

        except RateLimitError as e:
            self.logger.error(f"Rate limit error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "NETWORK_RATE_LIMIT"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except NetworkTimeoutError as e:
            self.logger.error(f"Network timeout predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "NETWORK_TIMEOUT"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except ConnectionFailedError as e:
            self.logger.error(f"Connection failure predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "NETWORK_CONNECTION_ERROR"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except ServerHTTPError as e:
            self.logger.error(f"Server HTTP error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "NETWORK_HTTP_ERROR"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except NetworkError as e:
            self.logger.error(f"Network error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "NETWORK_ERROR"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except SchemaParseError as e:
            self.logger.error(f"Schema parse error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "JSON_PARSE_ERROR"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except SchemaValidationError as e:
            self.logger.error(f"Schema validation error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "SCHEMA_VALIDATION_ERROR"
            self.last_predict_details["error_message"] = str(e)
            self.last_predict_details["error_details"] = getattr(e, "details", {})
            return "ERROR", 0.0
        except Exception as e:
            self.logger.error(f"Unexpected error predicting frame {frame_id}: {str(e)}")
            self.last_predict_details["error_type"] = "INTERNAL_ERROR"
            self.last_predict_details["error_message"] = str(e)
            return "ERROR", 0.0

    def _append_raw_prediction_log(self, log_entry: Dict[str, Any], max_bytes: int = 5 * 1024 * 1024) -> None:
        """Appends a record to raw predictions log with size rotation (delegates to raw_logger)."""
        self.raw_logger.append_entry(log_entry, max_bytes=max_bytes)
