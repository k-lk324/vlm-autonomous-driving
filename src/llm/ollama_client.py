import base64
import logging
import requests
import cv2
import numpy as np
from typing import List, Dict, Any

from .base_llm import BaseLLMClient
from src.core.exceptions import (
    NetworkTimeoutError,
    ConnectionFailedError,
    NetworkError
)

class OllamaClient(BaseLLMClient):
    """Client for local Ollama Vision models."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.url = config.get("url", "http://localhost:11434/api/generate")
        self.logger = logging.getLogger(__name__)

    def _encode_image(self, img: np.ndarray) -> str:
        """Convert OpenCV image to base64 string for Ollama API."""
        _, buffer = cv2.imencode('.jpg', img)
        return base64.b64encode(buffer).decode('utf-8')

    def generate(self, prompt: str, images: List[np.ndarray]) -> str:
        self.last_sleep_seconds = 0.0
        self._check_batch_sleep()

        # Ollama expects base64 encoded strings for images
        b64_images = [self._encode_image(img) for img in images]
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": b64_images,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            },
        }
        
        try:
            if self.thinking:
                payload["think"] = True
            else:
                payload["think"] = False
            
            response = requests.post(
                self.url, 
                json=payload, 
                timeout=(5, 60) 
            )
            response.raise_for_status()
        
            data = response.json()
            res = data.get("response", "").strip()
            if not res and "thinking" in data:
                res = data["thinking"].strip()
            return res
            
        except requests.exceptions.Timeout as e:
            self.logger.error("Ollama timed out. The server likely froze due to memory/GPU constraints.")
            raise NetworkTimeoutError(f"Ollama local server timed out (likely GPU/memory constraint): {e}") from e
            
        except requests.exceptions.ConnectionError as e:
            self.logger.error(f"Connection to Ollama server failed: {e}")
            raise ConnectionFailedError(f"Failed to connect to local Ollama instance at {self.url}. Is ollama running?") from e

        except requests.exceptions.RequestException as e:
            self.logger.error(f"Ollama request failed: {e}")
            raise NetworkError(f"Ollama request failed: {e}") from e