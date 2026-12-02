"""
src/core/predictor.py

Backward-compatibility facade module.
Re-exports SemanticDrivingPredictor, ResponseParser, SecondPassRefiner,
and RawPredictionLogger from src.core.prediction, along with legacy helper classes.
"""

from src.core.prediction import (
    SemanticDrivingPredictor,
    ResponseParser,
    ParseResult,
    SecondPassRefiner,
    RawPredictionLogger,
)
from src.core.preprocessor import Preprocessor
from src.core.prompt_builder import PromptBuilder
from src.detectors.yolo_detector import YoloDetector
from src.llm.base_llm import BaseLLMClient
from src.llm.gemini_client import GeminiClient
from src.llm.ollama_client import OllamaClient
from src.llm.llama_cpp_client import LlamaCppClient
from src.llm.groq_client import GroqClient
from src.llm.opencode_zen_client import OpenCodeZenClient


__all__ = [
    "SemanticDrivingPredictor",
    "ResponseParser",
    "ParseResult",
    "SecondPassRefiner",
    "RawPredictionLogger",
    "Preprocessor",
    "PromptBuilder",
    "YoloDetector",
    "BaseLLMClient",
    "GeminiClient",
    "OllamaClient",
    "LlamaCppClient",
    "GroqClient",
    "OpenCodeZenClient",
]