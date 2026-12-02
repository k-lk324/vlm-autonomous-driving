"""
classification.py

Handles multi-class classification evaluation for the Semantic Driving pipeline.
Supports semicolon-delimited sets of acceptable states for ambiguous frames.

Evaluation policy:
1. Acceptable-state accuracy is computed over the complete dataset. A prediction is
   correct when it belongs to the frame's acceptable-state set.
2. Standard per-class precision, recall, F1-score, macro averages, and conventional
   accuracy are computed only on successfully predicted frames with a single
   ground-truth state. Ambiguous frames are excluded from these single-label metrics.
3. System/inference failures (prediction == 'ERROR') are reported separately and are
   counted as incorrect in acceptable-state accuracy.
4. Average latency is computed only over successful predictions.
"""

from typing import Dict, Any, List
import pandas as pd
from sklearn.metrics import classification_report


def _parse_acceptable_states(value: Any) -> List[str]:
    """Parse a semicolon-delimited ground-truth field into normalized state labels."""
    if pd.isna(value):
        return []
    return [state.strip() for state in str(value).split(';') if state.strip()]


def _prediction_to_string(value: Any) -> str:
    """Normalize a prediction value to a comparable string."""
    if pd.isna(value) or value is None:
        return "ERROR"
    return str(value).strip()


def compute_classification_metrics(
    df: pd.DataFrame,
    pred_col: str,
    base_classes: List[str]
) -> Dict[str, Any]:
    """Compute classification and system-level evaluation metrics.

    Args:
        df: Prediction records containing at least ``ground_truth`` and ``pred_col``.
        pred_col: Prediction column, e.g. ``prediction`` or ``pass1_prediction``.
        base_classes: Valid semantic state labels.

    Returns:
        Dictionary containing:
        - Standard sklearn classification metrics on successful, unambiguous frames.
        - Acceptable-state accuracy on all frames.
        - Acceptable-state accuracy on successful predictions only.
        - Counts for ambiguous/unambiguous frames and inference failures.
        - Average latency over successful predictions only.
    """
    if pred_col not in df.columns:
        raise KeyError(f"Prediction column '{pred_col}' not found in DataFrame")
    if 'ground_truth' not in df.columns:
        raise KeyError("Ground-truth column 'ground_truth' not found in DataFrame")

    eval_df = df.copy()
    eval_df['_prediction'] = eval_df[pred_col].apply(_prediction_to_string)
    eval_df['_acceptable_states'] = eval_df['ground_truth'].apply(_parse_acceptable_states)
    eval_df['_is_error'] = eval_df['_prediction'].eq('ERROR')
    eval_df['_is_ambiguous'] = eval_df['_acceptable_states'].apply(lambda states: len(states) > 1)
    eval_df['_is_correct'] = eval_df.apply(
        lambda row: row['_prediction'] in row['_acceptable_states'], axis=1
    )

    total_count = len(eval_df)
    error_count = int(eval_df['_is_error'].sum())
    successful_count = total_count - error_count
    ambiguous_count = int(eval_df['_is_ambiguous'].sum())
    single_label_count = int((~eval_df['_is_ambiguous']).sum())

    correct_count = int(eval_df['_is_correct'].sum())
    acceptable_state_accuracy = (
        float(correct_count / total_count) if total_count > 0 else 0.0
    )

    successful_df = eval_df[~eval_df['_is_error']].copy()
    successful_correct_count = int(successful_df['_is_correct'].sum())
    successful_acceptable_accuracy = (
        float(successful_correct_count / len(successful_df))
        if len(successful_df) > 0 else 0.0
    )

    # Conventional multi-class metrics require a unique ground-truth label.
    # Therefore ambiguous samples are excluded, as are rows with no semantic
    # prediction (ERROR). Their impact is still visible in acceptable-state
    # accuracy and the separately reported error rate.
    single_label_valid_df = successful_df[~successful_df['_is_ambiguous']].copy()
    single_label_valid_df = single_label_valid_df[
        single_label_valid_df['_acceptable_states'].apply(len).eq(1)
    ]

    y_true_eval = [states[0] for states in single_label_valid_df['_acceptable_states']]
    y_pred_eval = single_label_valid_df['_prediction'].tolist()

    if y_true_eval:
        report: Dict[str, Any] = classification_report(
            y_true_eval,
            y_pred_eval,
            labels=base_classes,
            output_dict=True,
            zero_division=0
        )
        single_label_accuracy = float(report.get('accuracy', 0.0))
    else:
        report = {}
        single_label_accuracy = 0.0

    # Dataset/system-level summary.
    report['total_samples'] = total_count
    report['successful_samples'] = successful_count
    report['error_count'] = error_count
    report['error_rate'] = float(error_count / total_count) if total_count > 0 else 0.0
    report['ambiguous_samples'] = ambiguous_count
    report['single_label_samples'] = single_label_count
    report['single_label_valid_samples'] = len(single_label_valid_df)

    # Primary set-valued correctness measure.
    report['acceptable_state_accuracy'] = acceptable_state_accuracy
    report['successful_acceptable_state_accuracy'] = successful_acceptable_accuracy

    # Backward-compatible aliases used elsewhere in the current evaluator.
    # ``raw_accuracy`` now has the explicit meaning of acceptable-state accuracy
    # over the full dataset; ``valid_accuracy`` is the same measure restricted to
    # successful predictions.
    report['raw_accuracy'] = acceptable_state_accuracy
    report['valid_accuracy'] = successful_acceptable_accuracy

    # Explicit conventional accuracy for the unambiguous classification subset.
    report['single_label_accuracy'] = single_label_accuracy

    # Detailed error categorization.
    if error_count > 0:
        if 'error_type' in eval_df.columns:
            error_rows = eval_df[eval_df['_is_error']]
            type_counts = error_rows['error_type'].fillna('UNKNOWN_ERROR').value_counts().to_dict()
            report['error_breakdown'] = {
                'total_errors': error_count,
                'by_type': {str(k): int(v) for k, v in type_counts.items()}
            }
        else:
            report['error_breakdown'] = {
                'total_errors': error_count,
                'by_type': {'UNSPECIFIED_ERROR': error_count}
            }

    # Latency should describe completed predictions, not failed calls that may
    # carry a placeholder latency of 0 ms.
    if 'latency_ms' in eval_df.columns:
        successful_latencies = pd.to_numeric(
            successful_df['latency_ms'], errors='coerce'
        ).dropna()
        report['average_latency_ms'] = (
            float(successful_latencies.mean()) if not successful_latencies.empty else 0.0
        )

    return report
