import time
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np


class BaseLLMClient(ABC):
    """
    Abstract base class for all LLM integrations.
    Ensures that any new model added (Gemini, Ollama, OpenAI, etc.) 
    adheres to a strict contract for the Semantic Driving pipeline.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get('model_name')
        self.temperature = config.get('temperature', 0.1)
        self.max_tokens = config.get('max_tokens', 256)
        self.thinking = config.get('thinking', False)
        
        # Batch pacing settings (e.g. sleep 1s every 100 requests)
        self.batch_sleep_interval = config.get('batch_sleep_interval', 0)
        self.batch_sleep_seconds = float(config.get('batch_sleep_seconds', 0.0))
        self.request_count = 0
        self.last_sleep_seconds = 0.0
        
    def _sleep(self, seconds: float):
        """
        Sleeps for specified seconds while recording sleep duration so it can be
        subtracted when calculating net inference latency for metrics.txt.
        """
        if seconds > 0:
            self.last_sleep_seconds += seconds
            time.sleep(seconds)

    def _check_batch_sleep(self):
        """
        Checks if request_count reached batch_sleep_interval and performs sleep if configured.
        Sleep duration is recorded in last_sleep_seconds so it is excluded from net latency.
        """
        self.request_count += 1
        if self.batch_sleep_interval > 0 and self.request_count % self.batch_sleep_interval == 0:
            if hasattr(self, 'logger') and self.logger:
                self.logger.info(
                    f"Reached request count {self.request_count} (batch interval {self.batch_sleep_interval}). "
                    f"Sleeping for {self.batch_sleep_seconds:.2f}s..."
                )
            self._sleep(self.batch_sleep_seconds)

    @abstractmethod
    def generate(self, prompt: str, images: List[np.ndarray]) -> str:
        """
        Takes a text prompt and a list of processed OpenCV images,
        sends them to the LLM, and returns the raw JSON string response.
        
        Args:
            prompt (str): The constructed text prompt (with YOLO context).
            images (List[np.ndarray]): Preprocessed BGR OpenCV images.
            
        Returns:
            str: The raw JSON string from the LLM.
        """
        pass