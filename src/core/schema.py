"""
Defines the expected JSON output structures from the LLMs.
Enforces required fields and validates data types with robust coercion.
"""

from typing import List, Optional, Union, Any
from pydantic import BaseModel, Field, field_validator, model_validator

class DetectedElement(BaseModel):
    """Schema for individual objects detected by the LLM (if asked)."""
    class_name: Optional[str] = None
    bbox: Optional[List[int]] = None # e.g., [x1, y1, x2, y2]
    confidence: Optional[float] = None

    @model_validator(mode='before')
    @classmethod
    def map_element_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Fallback 'element' or 'class' to 'class_name'
            if 'class_name' not in data:
                if 'element' in data:
                    data['class_name'] = str(data['element'])
                elif 'class' in data:
                    data['class_name'] = str(data['class'])
                else:
                    data['class_name'] = 'unknown'
        return data

class ADASPrediction(BaseModel):
    """
    The master schema for LLM outputs. 
    Handles both large models (using reasoning) and small models (using steps).
    """
    # REQUIRED: If the LLM omits this, Pydantic will throw a ValidationError
    recommended_state: str | None = Field(...)
    
    # OPTIONAL fields
    reasoning: Optional[str] = None
    step1_scan: Optional[Union[str, List[str]]] = None
    step2_check: Optional[Union[str, List[str]]] = None
    detected_elements: Optional[List[DetectedElement]] = []
    
    # Validation: Optional float between 0.0 and 1.0
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator('step1_scan', 'step2_check', mode='before')
    @classmethod
    def coerce_string(cls, v: Any) -> Optional[str]:
        if isinstance(v, list):
            return ", ".join(str(x) for x in v)
        if v is None:
            return None
        return str(v)