"""
src/core/prediction/parser.py

Response parser for language model outputs in the Semantic Driving pipeline.
Handles JSON extraction, Pydantic validation, regex fallbacks, and error classification.
"""

import re
import logging
from typing import List, Optional, Tuple, NamedTuple
from pydantic import ValidationError
from src.core.schema import ADASPrediction


class ParseResult(NamedTuple):
    """Encapsulates the structured output of parsing an LLM response."""
    state: str
    confidence: Optional[float]
    error_type: Optional[str]
    error_message: Optional[str]
    error_log_label: Optional[str]


class ResponseParser:
    """Parses, validates, and extracts driving state predictions and confidence scores from raw LLM outputs."""

    def __init__(self, valid_states: List[str]):
        """
        Initializes the response parser with allowed state labels.

        Args:
            valid_states (List[str]): List of valid driving states (e.g. ['INTERSECTION', 'NONE', ...]).
        """
        self.valid_states = valid_states
        self.logger = logging.getLogger(__name__)

    def extract_json_string(self, raw_str: str) -> str:
        """
        Strips markdown codeblocks and extracts the inner JSON payload string.

        Args:
            raw_str (str): Raw model response string.

        Returns:
            str: Cleaned JSON string.
        """
        cleaned = raw_str.strip()
        codeblock_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, re.DOTALL)
        if codeblock_match:
            return codeblock_match.group(1).strip()

        json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if json_match:
            return json_match.group(0).strip()

        return cleaned.strip('`').removeprefix('json').strip()

    def parse(self, raw_response: str, frame_id: str = "live_feed") -> ParseResult:
        """
        Parses raw model JSON responses via Pydantic, validates predicted state values against
        the valid system states, and applies regex fallback recovery on validation failures.

        Args:
            raw_response (str): Raw string output from LLM generation.
            frame_id (str): Identifier for the current frame.

        Returns:
            ParseResult: Parsed state, confidence, and error diagnostics.
        """
        cleaned_str = self.extract_json_string(raw_response)
        confidence: Optional[float] = None
        error_type: Optional[str] = None
        error_message: Optional[str] = None
        error_log_label: Optional[str] = None
        state: str = "ERROR"

        try:
            prediction_obj = ADASPrediction.model_validate_json(cleaned_str)
            rec_state = prediction_obj.recommended_state
            if rec_state == "null" or rec_state is None:
                rec_state = "NONE"

            rec_state = rec_state.upper()
            if rec_state not in self.valid_states:
                error_log_label = f"Invalid state value: {rec_state}"
                state = "UNKNOWN"
            else:
                state = rec_state

            confidence = prediction_obj.confidence

        except ValidationError as e:
            # Attempt regex recovery of state
            state_match = re.search(r'recommended_state[\"`\s]*:\s*[\"`\s]*([A-Za-z_]+)', raw_response)
            if state_match:
                extracted_state = state_match.group(1).upper()
                if extracted_state in self.valid_states:
                    self.logger.info(f"Successfully recovered state '{extracted_state}' via fallback regex on {frame_id}")
                    state = extracted_state
                else:
                    self.logger.error(f"Schema Validation Error on {frame_id}: {e.errors()}")
                    self.logger.error(f"Raw output causing schema error: {raw_response}")
                    error_type = "SCHEMA_VALIDATION_ERROR"
                    error_message = f"Schema validation error: {e.errors()}"
                    error_log_label = "SCHEMA_VALIDATION_ERROR"
                    state = "ERROR"
            else:
                self.logger.error(f"Schema Validation Error on {frame_id}: {e.errors()}")
                self.logger.error(f"Raw output causing schema error: {raw_response}")
                error_type = "SCHEMA_VALIDATION_ERROR"
                error_message = f"Schema validation error: {e.errors()}"
                error_log_label = "SCHEMA_VALIDATION_ERROR"
                state = "ERROR"

            # Attempt regex recovery of confidence
            conf_match = re.search(r'[\"`\s]?confidence[\"`\s]*:\s*([0-9.]+)', raw_response)
            if conf_match:
                try:
                    c_val = float(conf_match.group(1))
                    if 0.0 <= c_val <= 1.0:
                        confidence = c_val
                except Exception:
                    pass

        except Exception as e:
            self.logger.error(f"Failed to parse JSON on {frame_id}: {str(e)}")
            error_type = "JSON_PARSE_ERROR"
            error_message = f"JSON parse error: {str(e)}"
            error_log_label = "JSON_PARSE_ERROR"
            state = "ERROR"

        return ParseResult(
            state=state,
            confidence=confidence,
            error_type=error_type,
            error_message=error_message,
            error_log_label=error_log_label
        )
