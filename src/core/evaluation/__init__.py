"""
evaluation package

Modular evaluation utilities for the Semantic Driving pipeline, covering:
- Standard multi-class classification reporting (classification.py)
- Confidence calibration and hallucination assessment (confidence.py)
- Visualization and plotting (plots.py)
- Batch report orchestration (evaluator.py)
"""

from src.core.evaluation.classification import compute_classification_metrics
from src.core.evaluation.confidence import compute_confidence_metrics
from src.core.evaluation.plots import (
    save_confusion_matrix_heatmap,
    save_calibration_curve_plot
)
from src.core.evaluation.evaluator import Evaluator

__all__ = [
    "Evaluator",
    "compute_classification_metrics",
    "compute_confidence_metrics",
    "save_confusion_matrix_heatmap",
    "save_calibration_curve_plot",
]
