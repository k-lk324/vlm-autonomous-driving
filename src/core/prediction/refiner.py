"""
src/core/prediction/refiner.py

Second-pass state refinement coordinator for the Semantic Driving pipeline.
Evaluates trigger conditions, constructs targeted disambiguation prompts, and resolves candidate states.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from src.core.prompt_builder import PromptBuilder


class SecondPassRefiner:
    """Manages conditional second-pass disambiguation inference for ambiguous state candidates."""

    def __init__(
        self,
        second_pass_config: Dict[str, Any],
        prompt_builder: PromptBuilder,
        valid_states: List[str]
    ):
        """
        Initializes the second-pass refiner.

        Args:
            second_pass_config (Dict[str, Any]): Configuration dictionary for second-pass settings.
            prompt_builder (PromptBuilder): Prompt builder instance.
            valid_states (List[str]): List of valid driving states.
        """
        self.config = second_pass_config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.state_candidates_map = self.config.get("state_candidates", {})
        self.prompt_template = self.config.get("prompt_template")
        self.prompt_builder = prompt_builder
        self.valid_states = valid_states
        self.logger = logging.getLogger(__name__)

    def should_refine(self, pass1_state: str) -> bool:
        """
        Checks whether second-pass refinement should be triggered for the given pass 1 state.

        Args:
            pass1_state (str): Predicted state from initial VLM pass.

        Returns:
            bool: True if second-pass refinement should run, False otherwise.
        """
        if not self.enabled or pass1_state not in self.state_candidates_map:
            return False

        candidates = self.state_candidates_map[pass1_state]
        return bool(candidates) and len(candidates) < len(self.valid_states)

    def get_candidate_states(self, pass1_state: str) -> List[str]:
        """
        Returns the candidate states for the given pass 1 state.

        Args:
            pass1_state (str): Predicted state from initial VLM pass.

        Returns:
            List[str]: Filtered list of candidate state strings.
        """
        return self.state_candidates_map.get(pass1_state, [])

    def build_refinement_prompt(
        self,
        pass1_state: str,
        preprocessing_config: Optional[Dict[str, Any]] = None,
        schema_mode: str = "cot",
        include_confidence: bool = True,
        yolo_context: Optional[str] = None
    ) -> str:
        """
        Constructs the second-pass disambiguation prompt.

        Args:
            pass1_state (str): Predicted state from Pass 1.
            preprocessing_config (Optional[Dict[str, Any]]): Active preprocessing configuration.
            schema_mode (str): Output schema style ('cot' or 'direct').
            include_confidence (bool): Whether to include confidence rating instructions.
            yolo_context (Optional[str]): Formatted spatial object detections from YOLOE.

        Returns:
            str: Assembled refinement prompt.
        """
        candidates = self.get_candidate_states(pass1_state)
        return self.prompt_builder.build_refinement_prompt(
            pass1_state=pass1_state,
            candidate_states=candidates,
            preprocessing_config=preprocessing_config,
            refinement_prompt_path=self.prompt_template,
            schema_mode=schema_mode,
            include_confidence=include_confidence,
            yolo_context=yolo_context
        )

    def resolve_final_state(
        self,
        pass1_state: str,
        pass1_confidence: Optional[float],
        pass2_state: str,
        pass2_confidence: Optional[float],
        frame_id: str = "live_feed"
    ) -> Tuple[str, Optional[float]]:
        """
        Resolves the final state and confidence, updating only if Pass 2 produced a valid candidate state.

        Args:
            pass1_state (str): Original state from Pass 1.
            pass1_confidence (Optional[float]): Original confidence from Pass 1.
            pass2_state (str): Predicted state from Pass 2.
            pass2_confidence (Optional[float]): Predicted confidence from Pass 2.
            frame_id (str): Frame identifier for logging.

        Returns:
            Tuple[str, Optional[float]]: Final resolved state and confidence score.
        """
        candidates = self.get_candidate_states(pass1_state)
        if pass2_state and pass2_state != "ERROR" and pass2_state in candidates:
            self.logger.info(
                f"Frame {frame_id}: Second pass refined state '{pass1_state}' -> '{pass2_state}' "
                f"(Candidates: {candidates})"
            )
            return pass2_state, pass2_confidence

        return pass1_state, pass1_confidence
