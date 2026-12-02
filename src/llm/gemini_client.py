import os
import base64
import time
import datetime
import json
import logging
import requests
import yaml
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from .base_llm import BaseLLMClient
from src.core.exceptions import (
    RateLimitError,
    NetworkTimeoutError,
    ConnectionFailedError,
    ServerHTTPError,
    NetworkError,
    SchemaParseError
)


class GeminiClient(BaseLLMClient):
    """
    Client for Google Gemini vision models using direct REST API requests.
    Supports auto rate-limiting, daily usage limits, and retry backoff.
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        load_dotenv()
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.base_url = config.get("base_url") or self.BASE_URL
        self.logger = logging.getLogger(__name__)
        self.last_usage_metadata: Dict[str, Any] = {}

        # Load rate limits & retry settings from limits.yaml if present
        limits_config = self._load_limits_config()
        matched_limits = {}
        
        # Substring match model name against limits.yaml keys
        for key, settings in limits_config.items():
            if key != "default" and key.lower() in self.model_name.lower():
                matched_limits = settings
                break
                
        # If no substring match, fallback to "default" key in limits.yaml
        if not matched_limits and "default" in limits_config:
            matched_limits = limits_config["default"]

        # If limits.yaml didn't specify or wasn't loaded, fallback to code-defined defaults
        if not matched_limits:
            matched_limits = {
                "requests_per_minute": 15,
                "daily_limit": 1500,
                "max_retries": 0,
                "backoff_factor": 2.0
            }

        self.requests_per_minute = config.get("requests_per_minute", matched_limits.get("requests_per_minute", 15))
        self.burst_requests = float(config.get("burst_requests", config.get("burst_capacity", matched_limits.get("burst_requests", matched_limits.get("burst_capacity", 2.0)))))
        self.daily_limit = config.get("daily_limit", matched_limits.get("daily_limit", 1500))
        self.max_retries = config.get("max_retries", matched_limits.get("max_retries", 0))
        self.backoff_factor = config.get("backoff_factor", matched_limits.get("backoff_factor", 2.0))
        
        # Request-Allowance Bucket state (1 ticket = 1 HTTP request permission)
        self._available_requests: float = self.burst_requests
        self._last_refill_time: float = time.perf_counter()
        self._last_request_time: Optional[float] = None

        self.logger.info(
            f"Initialized GeminiClient for {self.model_name}. "
            f"Limits: {self.requests_per_minute} RPM (Burst: {self.burst_requests} reqs), "
            f"{self.daily_limit} Daily Limit, Max Retries: {self.max_retries}."
        )

    def _load_limits_config(self) -> Dict[str, Any]:
        """Loads rate limits from limits.yaml if available."""
        limits_path = "limits.yaml"
        if os.path.exists(limits_path):
            try:
                with open(limits_path, "r") as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                self.logger.warning(f"Could not load limits.yaml: {e}")
        return {}

    def _parse_time_str(self, val: Any) -> float:
        """Parses time strings like '7.66s', '2m59.56s', '500ms', or '2' into float seconds."""
        try:
            val_str = str(val).strip()
            if val_str.endswith("ms"):
                return float(val_str[:-2]) / 1000.0
            elif val_str.endswith("s") and "m" in val_str:
                parts = val_str[:-1].split("m")
                return float(parts[0]) * 60.0 + float(parts[1])
            elif val_str.endswith("s"):
                return float(val_str[:-1])
            else:
                return float(val_str)
        except Exception:
            return 0.0

    def _extract_retry_delay(self, response: Optional[requests.Response], default_delay: float) -> float:
        """Extracts exact sleep duration from Gemini headers or error body if available."""
        if response is None:
            return default_delay

        # 1. Check HTTP Headers (Retry-After)
        headers = getattr(response, "headers", {}) or {}
        for header_key in ["retry-after", "Retry-After"]:
            val = headers.get(header_key)
            if val:
                parsed_sec = self._parse_time_str(val)
                if parsed_sec > 0:
                    return parsed_sec

        # 2. Check JSON error body for Google RPC RetryInfo
        try:
            data = response.json()
            error = data.get("error", {})
            for detail in error.get("details", []):
                if isinstance(detail, dict):
                    if "RetryInfo" in detail.get("@type", ""):
                        delay_str = detail.get("retryDelay")
                        if delay_str:
                            parsed_sec = self._parse_time_str(delay_str)
                            if parsed_sec > 0:
                                return parsed_sec
        except Exception:
            pass

        return default_delay

    def _check_rate_limits_and_increment(self, is_retry: bool = False) -> None:
        """
        Enforces requests_per_minute (RPM) client-side pacing using a Request-Allowance Bucket
        and daily request limits per model. Persists tracking across processes to support parameter sweeps.
        """
        if not self.requests_per_minute and not self.daily_limit:
            return
            
        tracking_path = "logs/gemini_usage_tracking.json"
        os.makedirs(os.path.dirname(tracking_path), exist_ok=True)
        
        today = str(datetime.date.today())
        model_key = self.model_name or "default_model"
        
        full_data = {"date": today, "models": {}}
        if os.path.exists(tracking_path):
            try:
                with open(tracking_path, 'r') as f:
                    loaded = json.load(f)
                    if loaded.get("date") == today:
                        full_data["date"] = today
                        full_data["models"] = loaded.get("models", {})
            except Exception:
                pass

        if model_key not in full_data["models"]:
            full_data["models"][model_key] = {"request_count": 0, "timestamps": []}

        model_data = full_data["models"][model_key]
        
        # 1. Daily Limit Check (Per-Model)
        if self.daily_limit and model_data["request_count"] >= self.daily_limit:
            raise RuntimeError(
                f"Gemini model '{model_key}' daily safety limit of {self.daily_limit} requests reached. "
                "To continue, increase or disable this limit in limits.yaml."
            )
            
        # 2. Request-Allowance Bucket Pacing (RPM)
        if self.requests_per_minute:
            refill_rate = self.requests_per_minute / 60.0  # requests refilled per second
            now_mono = time.perf_counter()
            
            # Step A: Refill available request tickets based on elapsed monotonic time
            elapsed = max(0.0, now_mono - self._last_refill_time)
            self._available_requests = min(self.burst_requests, self._available_requests + elapsed * refill_rate)
            self._last_refill_time = now_mono
            
            # If bucket has less than 1.0 request ticket, sleep only until 1.0 ticket is refilled
            if self._available_requests < 1.0:
                needed = 1.0 - self._available_requests
                sleep_time = needed / refill_rate
                if sleep_time > 0.001:
                    self.logger.info(
                        f"Request allowance depleted for '{model_key}' ({self.requests_per_minute} RPM). "
                        f"Sleeping for {sleep_time:.2f}s to refill request budget..."
                    )
                    self._sleep(sleep_time)
                    # Update refill state after sleep
                    now_mono = time.perf_counter()
                    elapsed = max(0.0, now_mono - self._last_refill_time)
                    self._available_requests = min(self.burst_requests, self._available_requests + elapsed * refill_rate)
                    self._last_refill_time = now_mono
                    
            # Deduct 1 request ticket for current call
            self._available_requests = max(0.0, self._available_requests - 1.0)
            
            # Step B: Enforce 60-second rolling window ceiling
            while True:
                now_wall = time.time()
                model_data["timestamps"] = [ts for ts in model_data["timestamps"] if now_wall - ts < 60.0]
                
                if len(model_data["timestamps"]) >= self.requests_per_minute:
                    oldest_ts = model_data["timestamps"][0]
                    sleep_time = 60.0 - (now_wall - oldest_ts)
                    if sleep_time > 0:
                        self.logger.info(
                            f"Enforcing 60s rate limit window for '{model_key}' ({self.requests_per_minute} RPM). "
                            f"Sleeping for {sleep_time:.2f} seconds..."
                        )
                        self._sleep(sleep_time)
                        continue
                break
                
        # 3. Commit current request to in-memory state and disk tracking
        now_mono = time.perf_counter()
        now_wall = time.time()
        self._last_request_time = now_mono
        model_data["timestamps"].append(now_wall)
        if not is_retry:
            model_data["request_count"] += 1
        
        try:
            with open(tracking_path, 'w') as f:
                json.dump(full_data, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Could not update rate-limit tracking file: {e}")

    def _encode_image(self, img: np.ndarray) -> str:
        """Convert OpenCV image to base64 string."""
        _, buffer = cv2.imencode('.jpg', img)
        return base64.b64encode(buffer).decode('utf-8')

    def generate(self, prompt: str, images: List[np.ndarray]) -> str:
        """
        Sends the text prompt and processed OpenCV images to the Gemini REST API.
        """
        self.last_sleep_seconds = 0.0
        self._check_batch_sleep()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")
            
        parts = [{"text": prompt}]
        for img in images:
            b64_data = self._encode_image(img)
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": b64_data
                }
            })
            
        payload = {
            "contents": [{
                "parts": parts
            }],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json"
            }
        }
        
        url = f"{self.base_url}/{self.model_name}:generateContent"
        
        response = None
        for attempt in range(self.max_retries + 1):
            # Check rate limits and apply client-side RPM pacing before firing
            self._check_rate_limits_and_increment(is_retry=(attempt > 0))
            
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key,
                    },
                    timeout=(5, 15)
                )
                
                # Check for rate limit (429) or server errors (>= 500)
                if response.status_code == 429:
                    if attempt < self.max_retries:
                        min_interval = (60.0 / self.requests_per_minute) if self.requests_per_minute else 4.0
                        fallback_sleep = max(min_interval * 1.5, (self.backoff_factor ** attempt) * 5.0)
                        sleep_time = self._extract_retry_delay(response, fallback_sleep)
                        self.logger.warning(
                            f"Gemini API 429 Too Many Requests. "
                            f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                        )
                        self._sleep(sleep_time)
                        continue
                    else:
                        raise RateLimitError(
                            f"Gemini API HTTP 429 Rate Limit Exceeded (Daily quota or RPM limit reached) after {self.max_retries} retries.",
                            details={"attempts": self.max_retries + 1, "model": self.model_name}
                        )
                elif response.status_code >= 500:
                    if attempt < self.max_retries:
                        sleep_time = (self.backoff_factor ** attempt) * 2.0
                        self.logger.warning(
                            f"Gemini API server error {response.status_code}. "
                            f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                        )
                        self._sleep(sleep_time)
                        continue
                    else:
                        raise ServerHTTPError(
                            f"Gemini API server error HTTP {response.status_code}: {response.text}",
                            status_code=response.status_code,
                            details={"attempts": self.max_retries + 1, "model": self.model_name}
                        )
                elif response.status_code >= 400:
                    raise ServerHTTPError(
                        f"Gemini API HTTP {response.status_code} Error: {response.text}",
                        status_code=response.status_code
                    )
                        
                response.raise_for_status()
                break
                
            except requests.exceptions.Timeout as e:
                if attempt < self.max_retries:
                    sleep_time = (self.backoff_factor ** attempt) * 2.0
                    self.logger.warning(
                        f"Gemini request timed out: {e}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                    )
                    self._sleep(sleep_time)
                    continue
                else:
                    raise NetworkTimeoutError(
                        f"Gemini API request timed out after {self.max_retries} retries (Connect: 5s, Read: 15s): {e}",
                        details={"attempts": self.max_retries + 1}
                    ) from e
            except requests.exceptions.ConnectionError as e:
                if attempt < self.max_retries:
                    sleep_time = (self.backoff_factor ** attempt) * 2.0
                    self.logger.warning(
                        f"Gemini connection failed: {e}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                    )
                    self._sleep(sleep_time)
                    continue
                else:
                    raise ConnectionFailedError(
                        f"Failed to establish connection to Gemini API endpoint: {e}",
                        details={"attempts": self.max_retries + 1}
                    ) from e
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries:
                    sleep_time = (self.backoff_factor ** attempt) * 2.0
                    self.logger.warning(
                        f"Gemini request failed: {e}. "
                        f"Retry {attempt + 1}/{self.max_retries} in {sleep_time:.2f}s..."
                    )
                    self._sleep(sleep_time)
                    continue
                else:
                    raise NetworkError(f"Gemini API network request failed: {e}") from e
                    
        if response is None:
            raise NetworkError("Gemini API call failed without receiving a response.")
            
        data = response.json()
        self.last_usage_metadata = data.get("usageMetadata", {})
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                raise SchemaParseError(f"No candidates returned from Gemini API: {data}", raw_response=json.dumps(data))
                
            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                raise SchemaParseError(f"No content parts in candidate response: {data}", raw_response=json.dumps(data))
                
            return parts[0].get("text", "")
        except (KeyError, IndexError) as e:
            raise SchemaParseError(f"Unexpected response structure from Gemini API: {data}", raw_response=json.dumps(data)) from e