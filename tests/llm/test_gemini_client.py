import unittest
from unittest.mock import patch, MagicMock
import time
import os
import json
import shutil
import tempfile
import yaml
import numpy as np
from src.llm.gemini_client import GeminiClient

class TestGeminiClientRateLimits(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir)
        
        # Ensure logs folder exists in the temp directory
        os.makedirs("logs", exist_ok=True)
        
        # Set dummy env variable
        os.environ["GEMINI_API_KEY"] = "fake-api-key"

    def tearDown(self):
        os.chdir(self.original_cwd)
        shutil.rmtree(self.temp_dir)

    def test_load_from_limits_yaml(self):
        # Create a mock limits.yaml file in the current temp dir
        mock_limits = {
            "gemini-1.5-pro": {
                "requests_per_minute": 3,
                "burst_requests": 2,
                "daily_limit": 30,
                "max_retries": 4,
                "backoff_factor": 1.5
            },
            "custom-model": {
                "requests_per_minute": 20,
                "burst_requests": 4,
                "daily_limit": 2000,
                "max_retries": 10,
                "backoff_factor": 3.0
            },
            "default": {
                "requests_per_minute": 12,
                "burst_requests": 2,
                "daily_limit": 1200,
                "max_retries": 6,
                "backoff_factor": 2.2
            }
        }
        with open("limits.yaml", "w") as f:
            yaml.dump(mock_limits, f)

        # Test matched key
        client_pro = GeminiClient({"model_name": "gemini-1.5-pro"})
        self.assertEqual(client_pro.requests_per_minute, 3)
        self.assertEqual(client_pro.burst_requests, 2)
        self.assertEqual(client_pro.daily_limit, 30)
        self.assertEqual(client_pro.max_retries, 4)
        self.assertEqual(client_pro.backoff_factor, 1.5)

        # Test substring matching (e.g. customized name)
        client_custom = GeminiClient({"model_name": "my-custom-model-version-1"})
        self.assertEqual(client_custom.requests_per_minute, 20)
        self.assertEqual(client_custom.burst_requests, 4)
        self.assertEqual(client_custom.daily_limit, 2000)

        # Test default fallback key in limits.yaml
        client_unknown = GeminiClient({"model_name": "unknown-gemini-model"})
        self.assertEqual(client_unknown.requests_per_minute, 12)
        self.assertEqual(client_unknown.burst_requests, 2)
        self.assertEqual(client_unknown.daily_limit, 1200)
        self.assertEqual(client_unknown.max_retries, 6)
        self.assertEqual(client_unknown.backoff_factor, 2.2)

    @patch('requests.post')
    def test_daily_limit_exceeded(self, mock_post):
        client = GeminiClient({
            "model_name": "gemini-1.5-pro",
            "requests_per_minute": 10,
            "daily_limit": 2
        })
        
        # Mock successful responses
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"INTERSECTION\"}"}]}
            }]
        }
        mock_post.return_value = mock_response

        # First and second requests should succeed
        client.generate("prompt", [])
        client.generate("prompt", [])
        
        # Third request should raise RuntimeError due to daily safety limit
        with self.assertRaises(RuntimeError) as context:
            client.generate("prompt", [])
        
        self.assertIn("daily safety limit", str(context.exception))

    @patch('src.llm.base_llm.BaseLLMClient._sleep')
    @patch('requests.post')
    def test_retry_on_429_fallback(self, mock_post, mock_sleep):
        client = GeminiClient({
            "model_name": "gemini-1.5-pro",
            "requests_per_minute": None, # disable pacing to test retry calculation
            "daily_limit": None,
            "max_retries": 2,
            "backoff_factor": 1.0
        })

        # Mock first response as 429 without Retry-After header/body, second as 200
        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.headers = {}
        mock_429.json.return_value = {}
        
        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"PARKING\"}"}]}
            }]
        }
        
        mock_post.side_effect = [mock_429, mock_200]

        result = client.generate("prompt", [])
        
        self.assertEqual(result, "{\"recommended_state\": \"PARKING\"}")
        self.assertEqual(mock_post.call_count, 2)
        # Fallback delay is max(min_interval * 1.5, (1.0 ** 0) * 5.0) = 6.0s (min_interval defaults to 4.0s)
        mock_sleep.assert_called_with(6.0)

    @patch('src.llm.base_llm.BaseLLMClient._sleep')
    @patch('requests.post')
    def test_retry_on_429_with_retry_after_header(self, mock_post, mock_sleep):
        client = GeminiClient({
            "model_name": "gemini-1.5-pro",
            "requests_per_minute": None,
            "daily_limit": None,
            "max_retries": 2
        })

        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.headers = {"retry-after": "7.5s"}
        mock_429.json.return_value = {}

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"ROUNDABOUT\"}"}]}
            }]
        }

        mock_post.side_effect = [mock_429, mock_200]

        result = client.generate("prompt", [])
        self.assertEqual(result, "{\"recommended_state\": \"ROUNDABOUT\"}")
        mock_sleep.assert_called_with(7.5)

    @patch('src.llm.base_llm.BaseLLMClient._sleep')
    @patch('requests.post')
    def test_retry_on_429_with_retry_info_payload(self, mock_post, mock_sleep):
        client = GeminiClient({
            "model_name": "gemini-3.5-flash-lite",
            "requests_per_minute": None,
            "daily_limit": None,
            "max_retries": 2
        })

        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.headers = {}
        mock_429.json.return_value = {
            "error": {
                "code": 429,
                "message": "Resource exhausted",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "6.2s"
                    }
                ]
            }
        }

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"NONE\"}"}]}
            }]
        }

        mock_post.side_effect = [mock_429, mock_200]

        result = client.generate("prompt", [])
        self.assertEqual(result, "{\"recommended_state\": \"NONE\"}")
        mock_sleep.assert_called_with(6.2)

    @patch('src.llm.base_llm.BaseLLMClient._sleep')
    @patch('requests.post')
    def test_request_bucket_burst_and_refill_pacing(self, mock_post, mock_sleep):
        client = GeminiClient({
            "model_name": "gemini-3.5-flash-lite",
            "requests_per_minute": 12, # refill_rate = 12/60 = 0.2 req/s (5.0s per request)
            "burst_requests": 2,       # allows 2 requests with 0s delay
            "daily_limit": 100,
            "max_retries": 1
        })

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"INTERSECTION\"}"}]}
            }]
        }
        mock_post.return_value = mock_response

        # Request 1: Burst ticket 1 consumed -> 0.0s sleep
        client.generate("prompt 1", [])
        self.assertEqual(mock_sleep.call_count, 0)
        
        # Request 2: Burst ticket 2 consumed -> 0.0s sleep (Crucial for Live Two-Pass Refinement!)
        client.generate("prompt 2", [])
        self.assertEqual(mock_sleep.call_count, 0)
        
        # Request 3: Bucket depleted -> Must sleep for 1 full request refill (~5.0s)
        client.generate("prompt 3", [])
        self.assertEqual(mock_sleep.call_count, 1)
        slept_duration = mock_sleep.call_args[0][0]
        self.assertTrue(4.5 <= slept_duration <= 5.0)

    @patch('requests.post')
    def test_retries_do_not_overcount_daily_limit(self, mock_post):
        client = GeminiClient({
            "model_name": "gemini-3.5-flash-lite",
            "requests_per_minute": None,
            "daily_limit": 2,
            "max_retries": 3
        })

        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.headers = {}
        mock_429.json.return_value = {}

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.json.return_value = {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "{\"recommended_state\": \"NONE\"}"}]}
            }]
        }

        # Request 1 encounters two 429s, then succeeds on 3rd attempt
        mock_post.side_effect = [mock_429, mock_429, mock_200, mock_200]
        
        client.generate("prompt 1", [])
        
        with open("logs/gemini_usage_tracking.json", "r") as f:
            tracking_data = json.load(f)
            # request_count should be exactly 1, not 3
            self.assertEqual(tracking_data["models"]["gemini-3.5-flash-lite"]["request_count"], 1)

        # Request 2 succeeds directly
        client.generate("prompt 2", [])
        with open("logs/gemini_usage_tracking.json", "r") as f:
            tracking_data = json.load(f)
            self.assertEqual(tracking_data["models"]["gemini-3.5-flash-lite"]["request_count"], 2)


if __name__ == '__main__':
    unittest.main()
