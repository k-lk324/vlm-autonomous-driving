import os
import re
import base64
import logging
import requests
import cv2
import numpy as np
from typing import List, Dict, Any
from dotenv import load_dotenv

from .base_llm import BaseLLMClient


class OpenCodeZenClient(BaseLLMClient):
    """Client for OpenCode Zen vision models via OpenAI-compatible API."""

    BASE_URL = "https://opencode.ai/zen/v1"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        load_dotenv()
        self.api_key = os.environ.get("OPENCODE_API_KEY")
        self.base_url = config.get("base_url") or self.BASE_URL
        self.logger = logging.getLogger(__name__)

        self.max_retries = config.get("max_retries", 0)
        self.backoff_factor = config.get("backoff_factor", 2.0)
        self.rate_limit_stats = {}

        self.logger.info(
            f"Initialized OpenCodeZenClient for {self.model_name} at {self.base_url}."
        )

    def _encode_image(self, img: np.ndarray) -> str:
        """Convert OpenCV image to base64 data URI."""
        _, buffer = cv2.imencode('.jpg', img)
        b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"

    def _parse_time_str(self, val: str) -> float:
        """Parses time strings like '7.66s', '2m59.56s', '500ms', or '2' into float seconds."""
        try:
            val = str(val).strip()
            if val.endswith("ms"):
                return float(val[:-2]) / 1000.0
            elif val.endswith("s") and "m" in val:
                parts = val[:-1].split("m")
                return float(parts[0]) * 60.0 + float(parts[1])
            elif val.endswith("s"):
                return float(val[:-1])
            else:
                return float(val)
        except Exception:
            return 0.0

    def _extract_retry_delay(self, response: requests.Response, default_delay: float) -> float:
        """Extracts exact sleep duration from response headers if available."""
        if response is None:
            return default_delay

        headers = response.headers
        for header_key in ["retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"]:
            val = headers.get(header_key)
            if val:
                parsed_sec = self._parse_time_str(val)
                if parsed_sec > 0:
                    return parsed_sec

        return default_delay

    def _extract_rate_limit_stats(self, response: requests.Response) -> Dict[str, Any]:
        """Extracts rate limit statistics for logging and monitoring."""
        if response is None:
            return {}
        h = response.headers
        stats = {}
        for key in ["x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                    "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
                    "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens", "retry-after"]:
            if key in h:
                stats[key] = h[key]
        return stats

    def generate(self, prompt: str, images: List[np.ndarray]) -> str:
        self.last_sleep_seconds = 0.0
        if not self.api_key:
            raise ValueError("OPENCODE_API_KEY environment variable is not set.")

        content: list = [{"type": "text", "text": prompt}]
        for img in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": self._encode_image(img)}
            })

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        url = f"{self.base_url}/chat/completions"

        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=(5, 60),
                )

                if response.status_code == 429:
                    if attempt < self.max_retries:
                        fallback_sleep = (self.backoff_factor ** attempt) * 2.0
                        sleep_time = self._extract_retry_delay(response, fallback_sleep)
                        stats = self._extract_rate_limit_stats(response)
                        self.logger.warning(
                            f"OpenCode Zen API 429 Rate Limit hit. Server requested wait of {sleep_time:.2f}s "
                            f"(Retry {attempt + 1}/{self.max_retries}). Headers: {stats}"
                        )
                        self._sleep(sleep_time)
                        continue
                    else:
                        raise RuntimeError(f"OpenCode Zen API 429 Rate Limit Exceeded: {response.text}")
                elif response.status_code >= 500:
                    if attempt < self.max_retries:
                        sleep_time = (self.backoff_factor ** attempt) * 2.0
                        self.logger.warning(
                            f"OpenCode Zen API server error {response.status_code}. Response: {response.text}. "
                            f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                        )
                        self._sleep(sleep_time)
                        continue
                    else:
                        raise RuntimeError(f"OpenCode Zen API Server Error {response.status_code}: {response.text}")
                elif response.status_code >= 400:
                    # Client errors (400 Bad Request, 401 Unauthorized, 404 Not Found) should fail immediately with full server error text
                    raise RuntimeError(f"OpenCode Zen API {response.status_code} Error: {response.text}")

                response.raise_for_status()
                break

            except requests.exceptions.RequestException as e:
                err_body = f" | Details: {e.response.text}" if hasattr(e, 'response') and e.response is not None and e.response.text else ""
                if attempt < self.max_retries and (not hasattr(e, 'response') or e.response is None or e.response.status_code not in range(400, 429)):
                    fallback_sleep = (self.backoff_factor ** attempt) * 2.0
                    sleep_time = self._extract_retry_delay(response if 'response' in locals() else None, fallback_sleep)
                    self.logger.warning(
                        f"OpenCode Zen request failed: {e}{err_body}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                    )
                    self._sleep(sleep_time)
                    continue
                else:
                    raise RuntimeError(f"OpenCode Zen request failed: {e}{err_body}") from e

        if response is None:
            raise RuntimeError("OpenCode Zen API call failed without a valid response.")

        self.rate_limit_stats = self._extract_rate_limit_stats(response)
        data = response.json()
        try:
            choice = data["choices"][0]
            message = choice.get("message", {})
            res_content = message.get("content")
            
            # If content is empty or None, fallback to reasoning text and attempt JSON block extraction
            if not res_content and message.get("reasoning"):
                reasoning_text = message.get("reasoning")
                cb = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", reasoning_text, re.DOTALL)
                if cb:
                    res_content = cb.group(1).strip()
                else:
                    jm = re.search(r"\{[^{}]*\"recommended_state\"[^{}]*\}", reasoning_text, re.DOTALL) or re.search(r"\{.*\}", reasoning_text, re.DOTALL)
                    if jm:
                        res_content = jm.group(0).strip()
                    else:
                        res_content = reasoning_text

            if res_content is None:
                raise KeyError("Neither content nor reasoning found in response message.")
            return res_content
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected response from OpenCode Zen API: {data}") from e
