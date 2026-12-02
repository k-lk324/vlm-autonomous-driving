import os
import re
from typing import Dict, Any, List, Optional

STATE_TRIGGER_DESCRIPTIONS = {
    "INTERSECTION": (
        "INTERSECTION\n"
        "- YES: Lane boundaries break or cross to form an open junction, OR you see stop signs or traffic lights."
    ),
    "PARKING": (
        "PARKING\n"
        "- YES: You see a blue square sign with a white \"P\", OR marked parking spaces on the ground (whether empty or containing parked cars).\n"
        "- NO: Do not choose this if you just see a car stopped in the normal driving lane."
    ),
    "ROUNDABOUT": (
        "ROUNDABOUT\n"
        "- YES: You see a circular roundabout sign with arrows, OR a painted white circle on the road surface indicating a traffic circle.\n"
        "- NO: Do not choose this for normal curved roads."
    ),
    "NONE": (
        "NONE\n"
        "- YES: Choose this state ONLY if none of the specific visual triggers for INTERSECTION, PARKING, or ROUNDABOUT match what you see."
    ),
}


class PromptBuilder:
    """
    Builds LLM prompts by loading a template and dynamically injecting:
    1. Image Layout Context (informing LLM about multi-panel stitched or multi-image preprocessing).
    2. JSON Schema Instructions (CoT vs Direct, Confidence vs No Confidence).
    3. Refinement prompts for second-pass state filtering with specific candidate trigger explanations.
    """
    def __init__(self, paths_config: Dict[str, Any]):
        self.base_prompt_path = paths_config.get("base_prompt", "prompts/base_prompt.txt")

    def _build_image_layout_section(self, prep_cfg: Dict[str, Any]) -> str:
        """
        Constructs an explicit explanation of attached images / stitched composite panels
        so vision LLMs interpret preprocessed views correctly.
        """
        if not prep_cfg:
            return ""

        include_raw = prep_cfg.get("include_raw", True)
        include_saliency = prep_cfg.get("include_saliency", False)
        include_cropped = prep_cfg.get("include_cropped", False)
        stitch_frames = prep_cfg.get("stitch_frames", False)

        views = []
        if include_raw:
            views.append("Raw RGB camera view")
        if include_saliency:
            views.append("Saliency / attention mask highlighting high-contrast features")
        if include_cropped:
            views.append("Zoomed center crop focused on the mid-ground")

        if not views:
            return ""

        if len(views) == 1 and not stitch_frames:
            return ""

        if stitch_frames and len(views) > 1:
            panel_positions = ["LEFT", "CENTER", "RIGHT"] if len(views) <= 3 else [f"PANEL {i+1}" for i in range(len(views))]
            items_text = "\n".join([f"- {pos} PANEL: {desc}" for pos, desc in zip(panel_positions, views)])
            return (
                "IMAGE INPUT LAYOUT\n"
                f"The provided image is a single stitched horizontal composite containing {len(views)} side-by-side preprocessed views of the SAME frame:\n"
                f"{items_text}\n"
                "Note: All panels represent the exact same moment in time. Use additional panels for feature inspection, but derive spatial positions from the raw RGB panel."
            )
        else:
            items_text = "\n".join([f"- Image {i+1}: {desc}" for i, desc in enumerate(views)])
            return (
                "IMAGE INPUT LAYOUT\n"
                f"You are provided with {len(views)} separate preprocessed image inputs for the SAME single time step (not sequential video frames):\n"
                f"{items_text}"
            )

    def _build_yolo_section(self, yolo_context: Optional[str]) -> str:
        """
        Constructs the YOLO object detections prompt section if detections are available.
        """
        if not yolo_context or not yolo_context.strip():
            return ""

        return (
            "OBJECT DETECTIONS (YOLOE)\n"
            f"{yolo_context.strip()}\n"
            "Use these spatial object detections to assist your driving state reasoning."
        )

    def _build_json_schema_instruction(self, schema_mode: str = "cot", include_confidence: bool = True) -> str:
        """
        Dynamically constructs schema instruction text based on CoT vs Direct and Confidence toggles.
        """
        if schema_mode == "direct":
            if include_confidence:
                return (
                    "OUTPUT RULES\n"
                    "Return ONLY a valid JSON object matching this schema:\n"
                    "{\n"
                    '  "recommended_state": "INTERSECTION | ROUNDABOUT | PARKING | NONE",\n'
                    '  "confidence": 0.95\n'
                    "}"
                )
            else:
                return (
                    "OUTPUT RULES\n"
                    "Return ONLY a valid JSON object matching this schema:\n"
                    "{\n"
                    '  "recommended_state": "INTERSECTION | ROUNDABOUT | PARKING | NONE"\n'
                    "}"
                )
        else:
            # Chain-of-Thought (cot)
            if include_confidence:
                return (
                    "OUTPUT RULES\n"
                    "Return ONLY a valid JSON object matching this schema:\n"
                    "{\n"
                    '  "step1_scan": "Briefly describe the relevant objects visible close ahead.",\n'
                    '  "step2_check": "State which specific triggers match what you see.",\n'
                    '  "detected_elements": [{"class_name": "string", "confidence": 0.95}],\n'
                    '  "recommended_state": "INTERSECTION | ROUNDABOUT | PARKING | NONE",\n'
                    '  "confidence": 0.95\n'
                    "}"
                )
            else:
                return (
                    "OUTPUT RULES\n"
                    "Return ONLY a valid JSON object matching this schema:\n"
                    "{\n"
                    '  "step1_scan": "Briefly describe the relevant objects visible close ahead.",\n'
                    '  "step2_check": "State which specific triggers match what you see.",\n'
                    '  "detected_elements": [{"class_name": "string"}],\n'
                    '  "recommended_state": "INTERSECTION | ROUNDABOUT | PARKING | NONE"\n'
                    "}"
                )

    def build(
        self,
        preprocessing_config: Optional[Dict[str, Any]] = None,
        prompt_path: Optional[str] = None,
        schema_mode: str = "cot",
        include_confidence: bool = True,
        yolo_context: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Loads the prompt template and injects image layout context, YOLO detections, and JSON schema rules.
        """
        target_path = prompt_path or self.base_prompt_path
        if not os.path.exists(target_path):
            target_path = self.base_prompt_path

        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Prompt template file not found at: {target_path}")

        with open(target_path, "r", encoding="utf-8") as f:
            template = f.read()

        # 1. Handle Image Layout section
        image_layout_section = self._build_image_layout_section(preprocessing_config) if preprocessing_config else ""
        if "{image_layout}" in template:
            template = template.replace("{image_layout}", image_layout_section + ("\n\n" if image_layout_section else ""))
        elif image_layout_section:
            template = image_layout_section + "\n\n" + template

        # 2. Handle YOLO Context section
        yolo_section = self._build_yolo_section(yolo_context)
        if "{yolo_context}" in template:
            template = template.replace("{yolo_context}", yolo_section + ("\n\n" if yolo_section else ""))
        elif yolo_section:
            template = template + "\n\n" + yolo_section
        else:
            template = template.replace("{yolo_context}", "")

        # 3. Handle JSON Schema instruction placeholder
        schema_instruction = self._build_json_schema_instruction(schema_mode, include_confidence)
        if "{json_schema_instruction}" in template:
            template = template.replace("{json_schema_instruction}", schema_instruction)
        elif "OUTPUT RULES" not in template and "OUTPUT" not in template:
            template = template + "\n\n" + schema_instruction

        template = re.sub(r'\n{3,}', '\n\n', template)

        return template.strip()

    def build_refinement_prompt(
        self,
        pass1_state: str,
        candidate_states: List[str],
        preprocessing_config: Optional[Dict[str, Any]] = None,
        refinement_prompt_path: Optional[str] = None,
        schema_mode: str = "cot",
        include_confidence: bool = True,
        yolo_context: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Builds a focused Second-Pass Refinement Prompt restricting VLM selection to candidate_states,
        including full trigger descriptions for each candidate state and optional YOLO detections.
        """
        schema_instruction = self._build_json_schema_instruction(schema_mode, include_confidence)
        cand_str = ", ".join(candidate_states)

        prompt_file = refinement_prompt_path or os.path.join(os.path.dirname(self.base_prompt_path), "refinement_prompt.txt")
        if os.path.exists(prompt_file):
            with open(prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        else:
            template = (
                "SYSTEM ROLE\n"
                "You are performing a second-pass focused refinement for a miniature autonomous car.\n\n"
                "INITIAL ASSESSMENT: {pass1_state}\n\n"
                "REFINED TASK\n"
                "Re-examine the image very carefully. Your choice is restricted ONLY to the following candidate states:\n"
                "{candidate_states_list}\n\n"
                "CANDIDATE STATES AND STRICT TRIGGERS\n"
                "{candidate_states_formatted}\n\n"
                "{image_layout}\n"
                "{yolo_context}\n"
                "{json_schema_instruction}"
            )

        formatted_blocks = []
        for idx, s in enumerate(candidate_states, 1):
            desc = STATE_TRIGGER_DESCRIPTIONS.get(s, f"{s}\n- Match visual triggers for {s}.")
            lines = desc.split("\n")
            formatted_blocks.append(f"{idx}. {lines[0]}\n" + "\n".join(lines[1:]))

        cand_fmt = "\n\n".join(formatted_blocks)

        template = template.replace("{pass1_state}", pass1_state)
        template = template.replace("{candidate_states_list}", cand_str)
        template = template.replace("{candidate_states_formatted}", cand_fmt)

        image_layout_section = self._build_image_layout_section(preprocessing_config) if preprocessing_config else ""
        if "{image_layout}" in template:
            template = template.replace("{image_layout}", image_layout_section + ("\n\n" if image_layout_section else ""))
        elif image_layout_section:
            template = image_layout_section + "\n\n" + template

        # Handle YOLO Context section
        yolo_section = self._build_yolo_section(yolo_context)
        if "{yolo_context}" in template:
            template = template.replace("{yolo_context}", yolo_section + ("\n\n" if yolo_section else ""))
        elif yolo_section:
            template = template + "\n\n" + yolo_section
        else:
            template = template.replace("{yolo_context}", "")

        if "{json_schema_instruction}" in template:
            template = template.replace("{json_schema_instruction}", schema_instruction)
        elif "OUTPUT RULES" not in template and "OUTPUT" not in template:
            template = template + "\n\n" + schema_instruction

        return re.sub(r'\n{3,}', '\n\n', template).strip()
