import unittest
from unittest.mock import patch, MagicMock
import os
import json
from src.llm.groq_client import GroqClient
from src.llm.opencode_zen_client import OpenCodeZenClient
from src.llm.ollama_client import OllamaClient
from src.core.prompt_builder import PromptBuilder


class TestGroqClient(unittest.TestCase):
    def setUp(self):
        os.environ["GROQ_API_KEY"] = "fake-groq-key"

    def test_init(self):
        client = GroqClient({"model_name": "qwen/qwen3.6-27b", "temperature": 0.1, "max_tokens": 1024})
        self.assertEqual(client.model_name, "qwen/qwen3.6-27b")
        self.assertEqual(client.api_key, "fake-groq-key")

    @patch('requests.post')
    def test_generate_success(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {
            "x-ratelimit-limit-requests": "14400",
            "x-ratelimit-remaining-requests": "14370"
        }
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "{\"recommended_state\": \"ROUNDABOUT\"}"}}]
        }
        mock_post.return_value = mock_response

        client = GroqClient({"model_name": "qwen/qwen3.6-27b"})
        res = client.generate("test prompt", [])
        self.assertIn("ROUNDABOUT", res)
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(client.rate_limit_stats.get("x-ratelimit-remaining-requests"), "14370")

    @patch('time.sleep')
    @patch('requests.post')
    def test_sleep_tracking_with_header_retry(self, mock_post, mock_sleep):
        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.headers = {"retry-after": "5", "x-ratelimit-reset-tokens": "7.66s"}

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.headers = {}
        mock_200.json.return_value = {
            "choices": [{"message": {"content": "{\"recommended_state\": \"PARKING\"}"}}]
        }
        
        mock_post.side_effect = [mock_429, mock_200]

        client = GroqClient({"model_name": "qwen/qwen3.6-27b", "max_retries": 1, "backoff_factor": 1.0})
        res = client.generate("test prompt", [])
        self.assertEqual(res, "{\"recommended_state\": \"PARKING\"}")
        # Should use exact retry-after header value (5.0s)
        self.assertEqual(client.last_sleep_seconds, 5.0)


class TestOpenCodeZenClient(unittest.TestCase):
    def setUp(self):
        os.environ["OPENCODE_API_KEY"] = "fake-opencode-key"

    def test_init(self):
        client = OpenCodeZenClient({"model_name": "mimo-v2.5-free", "temperature": 0.1, "max_tokens": 1024})
        self.assertEqual(client.model_name, "mimo-v2.5-free")
        self.assertEqual(client.api_key, "fake-opencode-key")

    @patch('requests.post')
    def test_generate_success(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {}
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "{\"recommended_state\": \"PARKING\"}"}}]
        }
        mock_post.return_value = mock_response

        client = OpenCodeZenClient({"model_name": "mimo-v2.5-free"})
        res = client.generate("test prompt", [])
        self.assertIn("PARKING", res)
        self.assertEqual(mock_post.call_count, 1)


class TestBatchSleepAndRefinement(unittest.TestCase):
    @patch('time.sleep')
    @patch('requests.post')
    def test_batch_sleep_pacing(self, mock_post, mock_sleep):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "{\"recommended_state\": \"NONE\"}"}
        mock_post.return_value = mock_response

        client = OllamaClient({
            "model_name": "qwen3.5:4b",
            "batch_sleep_interval": 2,
            "batch_sleep_seconds": 1.5
        })

        client.generate("prompt 1", [])
        self.assertEqual(client.request_count, 1)
        self.assertEqual(client.last_sleep_seconds, 0.0)

        client.generate("prompt 2", [])
        self.assertEqual(client.request_count, 2)
        self.assertEqual(client.last_sleep_seconds, 1.5)
        mock_sleep.assert_called_once_with(1.5)

    def test_build_refinement_prompt(self):
        pb = PromptBuilder({"base_prompt": "prompts/small_prompt.txt"})
        prompt = pb.build_refinement_prompt(
            pass1_state="NONE",
            candidate_states=["NONE", "INTERSECTION"]
        )
        self.assertIn("NONE", prompt)
        self.assertIn("NONE, INTERSECTION", prompt)


if __name__ == '__main__':
    unittest.main()
