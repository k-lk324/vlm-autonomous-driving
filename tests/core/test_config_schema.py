import os
import pytest
from src.core.config_schema import AppConfig

def test_app_config_load_default():
    config = AppConfig.from_yaml("config.yaml")
    assert config.system.active_llm in ["gemini", "ollama", "llama_cpp", "groq", "opencode_zen", "yoloe_baseline"]
    assert config.llm.gemini.temperature >= 0.0

def test_app_config_overrides():
    overrides = {
        "system.active_llm": "ollama",
        "llm.ollama.model_name": "gemma4:e4b",
        "llm.ollama.temperature": 0.0,
        "experiment.schema_mode": "direct",
        "experiment.include_confidence": False
    }
    config = AppConfig.from_yaml("config.yaml", overrides=overrides)
    assert config.system.active_llm == "ollama"
    assert config.llm.ollama.model_name == "gemma4:e4b"
    assert config.llm.ollama.temperature == 0.0
    assert config.experiment.schema_mode == "direct"
    assert config.experiment.include_confidence is False

def test_app_config_invalid_override():
    overrides = {
        "system.active_llm": "invalid_llm_type"
    }
    with pytest.raises(Exception):
        AppConfig.from_yaml("config.yaml", overrides=overrides)

def test_preprocessing_config_overrides():
    overrides = {
        "preprocessing.saliency_gamma": 0.5,
        "preprocessing.saliency_floor": 0.25,
        "preprocessing.crop_size_ratio": 0.65
    }
    config = AppConfig.from_yaml("config.yaml", overrides=overrides)
    assert config.preprocessing.saliency_gamma == 0.5
    assert config.preprocessing.saliency_floor == 0.25
    assert config.preprocessing.crop_size_ratio == 0.65
