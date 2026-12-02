"""
config_schema.py

Pydantic-backed configuration schema and loader for the Semantic Driving pipeline.
Enforces strict type validation, parameter bounds, default values, and pre-run checks.
"""

import os
import yaml
from typing import List, Dict, Any, Optional, Union, Tuple, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


def set_nested_dict_value(d: Dict[str, Any], path_keys: List[str], val: Any) -> None:
    """Helper to set nested values in dict based on dotted path keys."""
    for key in path_keys[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    
    target_key = path_keys[-1]
    # Cast boolean strings if needed
    if isinstance(val, str):
        if val.lower() in ("true", "yes", "1", "on"):
            parsed_val = True
        elif val.lower() in ("false", "no", "0", "off"):
            parsed_val = False
        else:
            try:
                parsed_val = yaml.safe_load(val)
            except Exception:
                parsed_val = val
    else:
        parsed_val = val

    d[target_key] = parsed_val


class SystemConfig(BaseModel):
    active_llm: Literal["gemini", "ollama", "llama_cpp", "groq", "opencode_zen", "yoloe_baseline"] = "gemini"
    valid_states: List[str] = Field(default_factory=lambda: ["INTERSECTION", "ROUNDABOUT", "PARKING", "NONE"])


class GeminiConfig(BaseModel):
    model_name: str = "gemini-3.5-flash-lite"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    thinking: bool = False
    max_retries: int = 2
    base_url: Optional[str] = None
    requests_per_minute: Optional[int] = None
    daily_limit: Optional[int] = None


class OllamaConfig(BaseModel):
    model_name: str = "gemma4:e4b"
    url: str = "http://localhost:11434/api/generate"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, gt=0)
    thinking: bool = False
    batch_sleep_interval: int = 100
    batch_sleep_seconds: float = 1.0


class LlamaCppConfig(BaseModel):
    model_path: str = "weights/Qwen3.5-4B-Q4_K_M.gguf"
    mmproj_path: Optional[str] = "weights/mmproj-F16.gguf"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, gt=0)


class GroqConfig(BaseModel):
    base_url: str = "https://api.groq.com/openai/v1"
    model_name: str = "qwen/qwen3.6-27b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    thinking: bool = False
    max_retries: int = 0


class OpenCodeZenConfig(BaseModel):
    base_url: str = "https://opencode.ai/zen/v1"
    model_name: str = "mimo-v2.5-free"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, gt=0)
    thinking: bool = False
    max_retries: int = 0


class LLMConfig(BaseModel):
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    llama_cpp: LlamaCppConfig = Field(default_factory=LlamaCppConfig)
    groq: GroqConfig = Field(default_factory=GroqConfig)
    opencode_zen: OpenCodeZenConfig = Field(default_factory=OpenCodeZenConfig)


class YOLOTextPromptConfig(BaseModel):
    enabled: bool = True
    confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    target_classes: List[str] = Field(default_factory=lambda: ["stop sign", "traffic light", "car"])


class YOLOVisualObjectConfig(BaseModel):
    name: str
    bbox: List[int]


class YOLOVisualReferImageConfig(BaseModel):
    path: Optional[str] = None
    refer_image: Optional[str] = None
    objects: List[YOLOVisualObjectConfig] = Field(default_factory=list)


class YOLOVisualPromptConfig(BaseModel):
    enabled: bool = True
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    refer_image: Optional[str] = None
    objects: Optional[List[YOLOVisualObjectConfig]] = None
    refer_images: Optional[List[Dict[str, Any]]] = None


class YOLOConfig(BaseModel):
    enabled: bool = False
    model_path: str = "yoloe-26s-seg.pt"
    confidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    text_prompt: YOLOTextPromptConfig = Field(default_factory=YOLOTextPromptConfig)
    visual_prompt: YOLOVisualPromptConfig = Field(default_factory=YOLOVisualPromptConfig)


class PreprocessingConfig(BaseModel):
    target_size: Union[int, List[int], Tuple[int, int]] = 448
    include_raw: bool = True
    include_saliency: bool = False
    include_cropped: bool = False
    stitch_frames: bool = False
    crop_bottom_percentage: int = Field(default=10, ge=0, le=90)
    saliency_gamma: float = Field(default=0.7, gt=0.0, le=5.0, description="Gamma contrast exponent (<1.0 lifts mid-tone saliency features)")
    saliency_floor: float = Field(default=0.1, ge=0.0, le=1.0, description="Minimum brightness floor (fraction in [0, 1]) to preserve background context")
    crop_size_ratio: float = Field(default=0.5, gt=0.0, lt=1.0, description="Center crop size as a fraction of full frame dimensions")


class ExperimentSettings(BaseModel):
    prompt_version: Literal["long", "short"] = "long"
    schema_mode: Literal["cot", "direct"] = "cot"
    include_confidence: bool = False


class PathsConfig(BaseModel):
    image_dir: str = "data/vlm_evaluation_set/"
    ground_truth: str = "data/vlm_evaluation_set/ground_truth_labels.csv"
    base_prompt: str = "prompts/base_prompt.txt"
    logs_dir: str = "logs/"
    runs_dir: str = "runs/"
    results_dir: Optional[str] = None


class SecondPassConfig(BaseModel):
    enabled: bool = False
    prompt_template: str = "prompts/refinement_prompt.txt"
    state_candidates: Dict[str, List[str]] = Field(default_factory=lambda: {
        "NONE": ["NONE", "INTERSECTION", "PARKING"],
        "INTERSECTION": ["INTERSECTION", "ROUNDABOUT"],
        "PARKING": ["PARKING", "INTERSECTION"],
        "ROUNDABOUT": ["ROUNDABOUT", "NONE"]
    })


class AppConfig(BaseModel):
    system: SystemConfig = Field(default_factory=SystemConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    yolo: YOLOConfig = Field(default_factory=YOLOConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    experiment: ExperimentSettings = Field(default_factory=ExperimentSettings)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    second_pass: SecondPassConfig = Field(default_factory=SecondPassConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str, overrides: Optional[Dict[str, Any]] = None) -> "AppConfig":
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
            
        with open(yaml_path, 'r', encoding='utf-8') as f:
            raw_data = yaml.safe_load(f) or {}

        if overrides:
            for k, v in overrides.items():
                set_nested_dict_value(raw_data, k.split('.'), v)

        return cls.model_validate(raw_data)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()
