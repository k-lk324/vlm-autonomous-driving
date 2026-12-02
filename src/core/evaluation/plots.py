"""
plots.py

Provides visual plotting utilities for confusion matrices, reliability curves,
and confidence distributions in the Semantic Driving pipeline.

Evaluation policy:
- Confusion matrices use only successful predictions from frames with exactly one
  acceptable ground-truth state.
- Confidence plots may use all successful predictions because correctness can be
  defined directly as membership in the acceptable-state set.
"""

from typing import List, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def _parse_acceptable_states(value: Any) -> List[str]:
    """Parse a semicolon-delimited ground-truth field into normalized state labels."""
    if pd.isna(value):
        return []
    return [state.strip() for state in str(value).split(';') if state.strip()]


def _prediction_to_string(value: Any) -> str:
    """Normalize prediction values for comparison."""
    if pd.isna(value) or value is None:
        return "ERROR"
    return str(value).strip()


def save_confusion_matrix_heatmap(
    df: pd.DataFrame,
    pred_col: str,
    base_classes: List[str],
    title: str,
    output_path: str
) -> None:
    """Generate a confusion matrix for successful, unambiguous samples only.

    Frames with multiple acceptable states are intentionally excluded because a
    conventional confusion matrix requires one fixed ground-truth class per sample.
    Inference failures (``ERROR``) are reported separately by the evaluator and are
    also excluded from this semantic confusion matrix.
    """
    if pred_col not in df.columns or 'ground_truth' not in df.columns:
        return

    eval_df = df.copy()
    eval_df['_prediction'] = eval_df[pred_col].apply(_prediction_to_string)
    eval_df['_acceptable_states'] = eval_df['ground_truth'].apply(_parse_acceptable_states)

    single_label_df = eval_df[
        (~eval_df['_prediction'].eq('ERROR'))
        & (eval_df['_acceptable_states'].apply(len).eq(1))
    ].copy()

    y_true_eval = [states[0] for states in single_label_df['_acceptable_states']]
    y_pred_eval = single_label_df['_prediction'].tolist()

    cm = confusion_matrix(y_true_eval, y_pred_eval, labels=base_classes)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=base_classes,
        yticklabels=base_classes
    )
    plt.xlabel('Predicted', fontsize=11)
    plt.ylabel('Actual', fontsize=11)
    plt.title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def save_calibration_curve_plot(
    df: pd.DataFrame,
    pred_col: str,
    conf_col: str,
    title: str,
    output_path: str
) -> None:
    """Generate a reliability diagram and confidence distribution plot.

    Confidence analysis can retain ambiguous frames because correctness is binary:
    a prediction is correct when it belongs to that frame's acceptable-state set.
    Failed predictions are excluded because they do not provide a valid semantic
    prediction/confidence pair.
    """
    if pred_col not in df.columns or conf_col not in df.columns or 'ground_truth' not in df.columns:
        return

    valid_df = df.copy()
    valid_df['_prediction'] = valid_df[pred_col].apply(_prediction_to_string)
    valid_df = valid_df[valid_df['_prediction'] != 'ERROR'].copy()

    valid_df['numeric_conf'] = pd.to_numeric(valid_df[conf_col], errors='coerce')
    valid_df = valid_df.dropna(subset=['numeric_conf'])
    valid_df = valid_df[
        (valid_df['numeric_conf'] >= 0.0) & (valid_df['numeric_conf'] <= 1.0)
    ]

    if valid_df.empty:
        return

    valid_df['_acceptable_states'] = valid_df['ground_truth'].apply(_parse_acceptable_states)
    valid_df['is_correct'] = valid_df.apply(
        lambda row: int(row['_prediction'] in row['_acceptable_states']), axis=1
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: reliability diagram.
    n_bins = 10
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs = []
    bin_accs = []
    bin_counts = []

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        if i == n_bins - 1:
            in_bin = valid_df[
                (valid_df['numeric_conf'] >= bin_lower)
                & (valid_df['numeric_conf'] <= bin_upper)
            ]
        else:
            in_bin = valid_df[
                (valid_df['numeric_conf'] >= bin_lower)
                & (valid_df['numeric_conf'] < bin_upper)
            ]

        if len(in_bin) > 0:
            bin_confs.append(float(in_bin['numeric_conf'].mean()))
            bin_accs.append(float(in_bin['is_correct'].mean()))
            bin_counts.append(len(in_bin))

    ax1.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration (y = x)')
    if bin_confs:
        ax1.plot(bin_confs, bin_accs, marker='o', color='#1f77b4', linewidth=2, label='Model calibration')
        for x, y, count in zip(bin_confs, bin_accs, bin_counts):
            ax1.annotate(
                f'n={count}',
                (x, y),
                textcoords='offset points',
                xytext=(0, 7),
                ha='center',
                fontsize=8
            )
        ax1.fill_between(
            bin_confs,
            bin_confs,
            bin_accs,
            color='#1f77b4',
            alpha=0.15,
            label='Calibration gap'
        )

    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    ax1.set_xlabel('Mean predicted confidence', fontsize=11)
    ax1.set_ylabel('Empirical accuracy', fontsize=11)
    ax1.set_title('Reliability diagram', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Panel 2: confidence distribution by correctness.
    correct_confs = valid_df[valid_df['is_correct'] == 1]['numeric_conf']
    incorrect_confs = valid_df[valid_df['is_correct'] == 0]['numeric_conf']

    bins = np.linspace(0.0, 1.0, 21)
    if not correct_confs.empty:
        ax2.hist(
            correct_confs,
            bins=bins,
            alpha=0.6,
            color='#2ca02c',
            label=f'Correct (n={len(correct_confs)}, μ={correct_confs.mean():.2f})',
            edgecolor='black'
        )
    if not incorrect_confs.empty:
        ax2.hist(
            incorrect_confs,
            bins=bins,
            alpha=0.6,
            color='#d62728',
            label=f'Incorrect (n={len(incorrect_confs)}, μ={incorrect_confs.mean():.2f})',
            edgecolor='black'
        )

    if not correct_confs.empty:
        ax2.axvline(correct_confs.mean(), color='#2ca02c', linestyle='--', linewidth=1.5)
    if not incorrect_confs.empty:
        ax2.axvline(incorrect_confs.mean(), color='#d62728', linestyle='--', linewidth=1.5)

    ax2.set_xlim([0, 1])
    ax2.set_xlabel('Confidence score', fontsize=11)
    ax2.set_ylabel('Sample count', fontsize=11)
    ax2.set_title('Confidence distribution by outcome', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
