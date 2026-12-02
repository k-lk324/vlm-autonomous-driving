"""
confidence.py

Provides confidence calibration, error-association, and confident hallucination metrics
for Vision-Language Model predictions in the Semantic Driving pipeline.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.metrics import roc_auc_score


def compute_confidence_metrics(
    df: pd.DataFrame, 
    pred_col: str, 
    conf_col: str = "confidence"
) -> Optional[Dict[str, Any]]:
    """Calculates confidence calibration, error-association, and confident hallucination metrics.

    Evaluates whether the model's self-reported confidence is well-calibrated (lower confidence
    is associated with incorrect predictions) or if the model is confidently hallucinating
    (producing errors with high confidence scores).

    Metrics computed:
        - Mean confidence by prediction outcome (correct vs incorrect) and confidence gap.
        - Point-biserial correlation between confidence and binary correctness.
        - AUROC for error detection and correctness discrimination.
        - Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) across 10 equal bins.
        - Brier score.
        - Overconfident error count and rate at >=0.80 and >=0.90 thresholds.
        - Confident hallucination rate across the full dataset.
        - Automated diagnosis string and detailed description.
        - 10-bin breakdown summary table.

    Args:
        df (pd.DataFrame): DataFrame containing prediction records, ground truth, and confidence scores.
        pred_col (str): Column name containing predictions (e.g. 'prediction' or 'pass1_prediction').
        conf_col (str, optional): Column name containing confidence scores. Defaults to "confidence".

    Returns:
        Optional[Dict[str, Any]]: Dictionary containing all confidence calibration metrics,
        or None if the confidence column is missing or contains no valid numeric data.
    """
    if conf_col not in df.columns:
        return None
        
    valid_df = df[df[pred_col] != 'ERROR'].copy() if pred_col in df.columns else df.copy()
    if conf_col not in valid_df.columns:
        return None
        
    valid_df['numeric_conf'] = pd.to_numeric(valid_df[conf_col], errors='coerce')
    valid_df = valid_df.dropna(subset=['numeric_conf'])
    
    # Ensure confidence values are strictly within [0.0, 1.0]
    valid_df = valid_df[(valid_df['numeric_conf'] >= 0.0) & (valid_df['numeric_conf'] <= 1.0)]
    
    if valid_df.empty:
        return None

    # Determine binary correctness for each evaluated row
    is_correct_list = []
    for _, row in valid_df.iterrows():
        pred = str(row[pred_col]) if not pd.isna(row[pred_col]) and row[pred_col] is not None else "ERROR"
        acceptable_truths = [x.strip() for x in str(row['ground_truth']).split(';')]
        is_correct = int(pred in acceptable_truths)
        is_correct_list.append(is_correct)
        
    valid_df['is_correct'] = is_correct_list
    
    total_samples = len(valid_df)
    correct_count = int(valid_df['is_correct'].sum())
    incorrect_count = int(total_samples - correct_count)
    
    # Confidence statistics by outcome
    mean_confidence_overall = float(valid_df['numeric_conf'].mean())
    std_confidence_overall = float(valid_df['numeric_conf'].std(ddof=0))
    
    correct_df = valid_df[valid_df['is_correct'] == 1]
    incorrect_df = valid_df[valid_df['is_correct'] == 0]
    
    mean_conf_correct = float(correct_df['numeric_conf'].mean()) if not correct_df.empty else 0.0
    std_conf_correct = float(correct_df['numeric_conf'].std(ddof=0)) if not correct_df.empty else 0.0
    
    mean_conf_incorrect = float(incorrect_df['numeric_conf'].mean()) if not incorrect_df.empty else 0.0
    std_conf_incorrect = float(incorrect_df['numeric_conf'].std(ddof=0)) if not incorrect_df.empty else 0.0
    
    confidence_gap = float(mean_conf_correct - mean_conf_incorrect) if (not correct_df.empty and not incorrect_df.empty) else 0.0
    
    # Point-biserial correlation (Confidence vs Binary Correctness)
    r_pb = 0.0
    p_val = 1.0
    if len(set(valid_df['is_correct'])) > 1 and std_confidence_overall > 1e-6:
        try:
            stat, p = pointbiserialr(valid_df['is_correct'], valid_df['numeric_conf'])
            r_pb = float(stat) if not np.isnan(stat) else 0.0
            p_val = float(p) if not np.isnan(p) else 1.0
        except Exception:
            r_pb = 0.0
            p_val = 1.0

    # AUROC for error detection (and correctness discrimination)
    auroc_error_detection = None
    auroc_correctness = None
    if len(set(valid_df['is_correct'])) > 1:
        try:
            # Target: 1 for errors, 0 for correct. Score: 1 - confidence (lower confidence => higher error probability)
            auroc_error_detection = float(roc_auc_score(1 - valid_df['is_correct'], 1 - valid_df['numeric_conf']))
            auroc_correctness = float(roc_auc_score(valid_df['is_correct'], valid_df['numeric_conf']))
        except Exception:
            pass
            
    # Brier Score: Mean squared difference of confidence vs binary correctness
    brier_score = float(np.mean((valid_df['numeric_conf'] - valid_df['is_correct']) ** 2))
    
    # Confident Hallucination / Overconfident Error counts and rates
    overconf_errors_80 = int(((valid_df['is_correct'] == 0) & (valid_df['numeric_conf'] >= 0.80)).sum())
    overconf_error_rate_80 = float(overconf_errors_80 / incorrect_count) if incorrect_count > 0 else 0.0
    confident_hallucination_rate_80 = float(overconf_errors_80 / total_samples) if total_samples > 0 else 0.0

    overconf_errors_90 = int(((valid_df['is_correct'] == 0) & (valid_df['numeric_conf'] >= 0.90)).sum())
    overconf_error_rate_90 = float(overconf_errors_90 / incorrect_count) if incorrect_count > 0 else 0.0
    confident_hallucination_rate_90 = float(overconf_errors_90 / total_samples) if total_samples > 0 else 0.0

    # Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) across 10 equal bins
    n_bins = 10
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_summary = []
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        if i == n_bins - 1:
            in_bin = valid_df[(valid_df['numeric_conf'] >= bin_lower) & (valid_df['numeric_conf'] <= bin_upper)]
        else:
            in_bin = valid_df[(valid_df['numeric_conf'] >= bin_lower) & (valid_df['numeric_conf'] < bin_upper)]
            
        bin_size = len(in_bin)
        if bin_size > 0:
            bin_acc = float(in_bin['is_correct'].mean())
            bin_conf = float(in_bin['numeric_conf'].mean())
            abs_diff = abs(bin_acc - bin_conf)
            
            ece += (bin_size / total_samples) * abs_diff
            if abs_diff > mce:
                mce = abs_diff
                
            if bin_conf - bin_acc > 0.05:
                status = "OVERCONFIDENT"
            elif bin_acc - bin_conf > 0.05:
                status = "UNDERCONFIDENT"
            else:
                status = "CALIBRATED"
                
            bins_summary.append({
                "bin_range": f"[{bin_lower:.1f}, {bin_upper:.1f}]",
                "sample_count": bin_size,
                "mean_confidence": round(bin_conf, 4),
                "accuracy": round(bin_acc, 4),
                "error_count": int(bin_size - in_bin['is_correct'].sum()),
                "calibration_status": status
            })
        else:
            bins_summary.append({
                "bin_range": f"[{bin_lower:.1f}, {bin_upper:.1f}]",
                "sample_count": 0,
                "mean_confidence": None,
                "accuracy": None,
                "error_count": 0,
                "calibration_status": "EMPTY"
            })
            
    # Automated Diagnostic Assessment
    if incorrect_count == 0:
        diagnosis = "NO_ERRORS_PERFECT_ACCURACY"
        description = "Model achieved 100% accuracy on evaluated frames."
    elif std_confidence_overall < 1e-4:
        diagnosis = "UNINFORMATIVE_CONSTANT_CONFIDENCE"
        description = "Confidence values are identical across all predictions, providing no error discernment."
    elif overconf_error_rate_80 >= 0.50 or r_pb <= 0.05:
        diagnosis = "CONFIDENTLY_HALLUCINATING"
        description = (
            f"Model is confidently hallucinating: {overconf_error_rate_80:.1%} of errors had >=0.80 confidence, "
            f"and correlation with correctness is {r_pb:.3f}."
        )
    elif r_pb > 0.20 and confidence_gap > 0.10 and overconf_error_rate_80 < 0.30:
        diagnosis = "CALIBRATED_ERROR_AWARE"
        description = (
            f"Model displays reliable error calibration: lower confidence strongly associates with wrong predictions "
            f"(correlation={r_pb:.3f}, confidence gap={confidence_gap:.3f})."
        )
    else:
        diagnosis = "MODERATELY_CALIBRATED"
        description = (
            f"Model shows moderate calibration (correlation={r_pb:.3f}, "
            f"confidence gap={confidence_gap:.3f}, overconfident error rate={overconf_error_rate_80:.1%})."
        )

    return {
        "total_evaluated_samples": total_samples,
        "correct_samples": correct_count,
        "incorrect_samples": incorrect_count,
        "mean_confidence_overall": round(mean_confidence_overall, 4),
        "std_confidence_overall": round(std_confidence_overall, 4),
        "mean_confidence_correct": round(mean_conf_correct, 4),
        "std_confidence_correct": round(std_conf_correct, 4),
        "mean_confidence_incorrect": round(mean_conf_incorrect, 4),
        "std_confidence_incorrect": round(std_conf_incorrect, 4),
        "confidence_gap": round(confidence_gap, 4),
        "point_biserial_correlation": round(r_pb, 4),
        "correlation_p_value": round(p_val, 6),
        "auroc_error_detection": round(auroc_error_detection, 4) if auroc_error_detection is not None else None,
        "auroc_correctness": round(auroc_correctness, 4) if auroc_correctness is not None else None,
        "expected_calibration_error_ece": round(float(ece), 4),
        "max_calibration_error_mce": round(float(mce), 4),
        "brier_score": round(brier_score, 4),
        "overconfident_error_count_80": overconf_errors_80,
        "overconfident_error_rate_80": round(overconf_error_rate_80, 4),
        "confident_hallucination_rate_80": round(confident_hallucination_rate_80, 4),
        "overconfident_error_count_90": overconf_errors_90,
        "overconfident_error_rate_90": round(overconf_error_rate_90, 4),
        "confident_hallucination_rate_90": round(confident_hallucination_rate_90, 4),
        "diagnosis": diagnosis,
        "diagnosis_description": description,
        "bins_breakdown": bins_summary
    }
