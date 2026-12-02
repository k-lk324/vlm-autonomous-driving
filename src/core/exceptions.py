"""
src/core/exceptions.py

Hierarchical exception classes for the Semantic Driving pipeline.
Enables precise error categorization (network failures, rate limits, JSON parsing, schema validation)
for experiment tracking and automated failure diagnosis.
"""

from typing import Optional, Dict, Any


class SemanticDrivingError(Exception):
    """Base exception for all errors in the Semantic Driving pipeline."""
    def __init__(self, message: str, error_type: str = "PIPELINE_ERROR", details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.details = details or {}


class LLMInferenceError(SemanticDrivingError):
    """Base exception for LLM generation and API communication failures."""
    def __init__(self, message: str, error_type: str = "LLM_INFERENCE_ERROR", details: Optional[Dict[str, Any]] = None):
        super().__init__(message, error_type=error_type, details=details)


class NetworkError(LLMInferenceError):
    """Base class for all network-related communication failures."""
    def __init__(self, message: str, error_type: str = "NETWORK_ERROR", status_code: Optional[int] = None, details: Optional[Dict[str, Any]] = None):
        details = details or {}
        if status_code is not None:
            details["status_code"] = status_code
        super().__init__(message, error_type=error_type, details=details)
        self.status_code = status_code


class RateLimitError(NetworkError):
    """Raised when an API rate limit (HTTP 429) or quota is exceeded."""
    def __init__(self, message: str, status_code: int = 429, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, error_type="NETWORK_RATE_LIMIT", status_code=status_code, details=details)


class NetworkTimeoutError(NetworkError):
    """Raised when an HTTP or socket request times out."""
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, error_type="NETWORK_TIMEOUT", status_code=None, details=details)


class ConnectionFailedError(NetworkError):
    """Raised when the client fails to connect to the LLM backend (e.g. server offline, DNS failure)."""
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, error_type="NETWORK_CONNECTION_ERROR", status_code=None, details=details)


class ServerHTTPError(NetworkError):
    """Raised when the LLM server returns a 5xx or unhandled 4xx error."""
    def __init__(self, message: str, status_code: int, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, error_type="NETWORK_HTTP_ERROR", status_code=status_code, details=details)


class SchemaParseError(LLMInferenceError):
    """Raised when model response string cannot be decoded as JSON."""
    def __init__(self, message: str, raw_response: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        details = details or {}
        if raw_response is not None:
            details["raw_response"] = raw_response
        super().__init__(message, error_type="JSON_PARSE_ERROR", details=details)
        self.raw_response = raw_response


class SchemaValidationError(LLMInferenceError):
    """Raised when JSON payload does not conform to expected schema or produces an invalid state."""
    def __init__(self, message: str, raw_response: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        details = details or {}
        if raw_response is not None:
            details["raw_response"] = raw_response
        super().__init__(message, error_type="SCHEMA_VALIDATION_ERROR", details=details)
        self.raw_response = raw_response
