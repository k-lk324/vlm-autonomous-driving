"""
evaluator.py

Orchestrates post-inference evaluation for the Semantic Driving pipeline.
Coordinates classification metrics, confidence calibration analysis, plot generation,
and isolated file reporting for metrics.txt and confidence_metrics.txt.
"""

from typing import Dict, Any, List, Optional
import os
import json
import pandas as pd

from src.core.evaluation.classification import compute_classification_metrics
from src.core.evaluation.confidence import compute_confidence_metrics
from src.core.evaluation.plots import (
    save_confusion_matrix_heatmap,
    save_calibration_curve_plot
)


class Evaluator:
    """Orchestrates comprehensive metric computation and visual report generation for evaluation runs.

    Coordinates classification metric computation (precision, recall, F1, accuracy, latency),
    confidence calibration analysis (ECE, MCE, Brier score, error association, confident hallucination rates),
    confusion matrix heatmaps, and calibration curve figures.

    Attributes:
        run_dir (str): Directory where prediction records, reports, and plot figures are saved.
        base_classes (List[str]): Fixed list of valid state classes (['INTERSECTION', 'NONE', 'PARKING', 'ROUNDABOUT']).
    """

    def __init__(self, run_dir: str):
        """Initializes the Evaluator for a specific evaluation run directory.

        Args:
            run_dir (str): Output directory path for saving metrics and visualization artifacts.
        """
        self.run_dir = run_dir
        self.base_classes = ["INTERSECTION", "NONE", "PARKING", "ROUNDABOUT"]

    def _compute_metrics_for_column(self, df: pd.DataFrame, pred_col: str) -> Dict[str, Any]:
        """Calculates classification metrics, accuracy, and error counts for a prediction column.

        Args:
            df (pd.DataFrame): Prediction records DataFrame.
            pred_col (str): Prediction column name.

        Returns:
            Dict[str, Any]: Classification report and error statistics dictionary.
        """
        return compute_classification_metrics(df, pred_col, self.base_classes)

    def _compute_confidence_metrics(
        self, 
        df: pd.DataFrame, 
        pred_col: str, 
        conf_col: str = "confidence"
    ) -> Optional[Dict[str, Any]]:
        """Calculates confidence calibration, error-association, and hallucination metrics.

        Args:
            df (pd.DataFrame): Prediction records DataFrame.
            pred_col (str): Prediction column name.
            conf_col (str, optional): Confidence score column name. Defaults to "confidence".

        Returns:
            Optional[Dict[str, Any]]: Confidence analysis dictionary, or None if confidence data is absent.
        """
        return compute_confidence_metrics(df, pred_col, conf_col)

    def _save_confusion_matrix(self, df: pd.DataFrame, pred_col: str, title: str, filename: str) -> None:
        """Saves a confusion matrix heatmap into the run directory.

        Args:
            df (pd.DataFrame): Prediction records DataFrame.
            pred_col (str): Prediction column name.
            title (str): Plot title.
            filename (str): Output PNG file basename.
        """
        output_path = os.path.join(self.run_dir, filename)
        save_confusion_matrix_heatmap(df, pred_col, self.base_classes, title, output_path)

    def _save_calibration_plot(self, df: pd.DataFrame, pred_col: str, conf_col: str, title: str, filename: str) -> None:
        """Saves a 2-panel reliability diagram and confidence distribution figure into the run directory.

        Args:
            df (pd.DataFrame): Prediction records DataFrame.
            pred_col (str): Prediction column name.
            conf_col (str): Confidence score column name.
            title (str): Super-title for the figure.
            filename (str): Output PNG file basename.
        """
        output_path = os.path.join(self.run_dir, filename)
        save_calibration_curve_plot(df, pred_col, conf_col, title, output_path)

    def generate_report(self, predictions: List[Dict[str, Any]]) -> None:
        """Generates all evaluation reports, metrics files, and visual plot artifacts for a predictions batch.

        Actions performed:
            1. Saves raw predictions to `predictions.json`.
            2. Computes primary classification metrics and saves them to `metrics.txt`.
            3. If Pass 2 refinement was active, calculates Pass 1 & Pass 2 classification metrics
               and refinement summary into `metrics.txt`.
            4. If confidence data is present, calculates confidence calibration and error association
               metrics and saves them into an isolated `confidence_metrics.txt` file (including
               `pass1_confidence_metrics` if Pass 2 was active).
            5. Generates primary confusion matrix heatmap `confusion_matrix.png` (plus Pass 1 & Pass 2
               heatmaps if Pass 2 active).
            6. Generates primary calibration curve plot `calibration_curve.png` (plus Pass 1 curve
               if Pass 2 active and confidence present).

        Args:
            predictions (List[Dict[str, Any]]): List of prediction records containing frame names,
            predicted states, ground truths, latencies, and optional confidence scores.
        """
        df = pd.DataFrame(predictions)
        os.makedirs(self.run_dir, exist_ok=True)
        
        # 1. Save raw predictions JSON
        df.to_json(os.path.join(self.run_dir, "predictions.json"), orient="records", indent=4)
        
        # 2. Compute primary classification metrics
        report = self._compute_metrics_for_column(df, 'prediction')

        # 3. Handle Pass 2 refinement metrics if Pass 2 was active
        has_pass2 = (
            ('pass2_triggered' in df.columns and df['pass2_triggered'].any()) or 
            ('pass2_prediction' in df.columns and df['pass2_prediction'].notna().any())
        )
        if has_pass2:
            report['pass1_metrics'] = self._compute_metrics_for_column(df, 'pass1_prediction')
            report['pass2_metrics'] = self._compute_metrics_for_column(df, 'prediction')
            
            pass2_trig_count = int(df['pass2_triggered'].sum()) if 'pass2_triggered' in df.columns else 0
            report['refinement_summary'] = {
                "total_frames": len(df),
                "pass2_triggered_count": pass2_trig_count,
                "pass1_raw_accuracy": report['pass1_metrics']['raw_accuracy'],
                "pass2_raw_accuracy": report['pass2_metrics']['raw_accuracy'],
                "accuracy_delta": report['pass2_metrics']['raw_accuracy'] - report['pass1_metrics']['raw_accuracy']
            }
        
        # Write standard classification metrics to metrics.txt
        with open(os.path.join(self.run_dir, "metrics.txt"), "w") as f:
            f.write(json.dumps(report, indent=4))

        # 4. Confidence Calibration & Error Association Analysis (written to confidence_metrics.txt)
        conf_report: Dict[str, Any] = {}
        conf_metrics = self._compute_confidence_metrics(df, 'prediction', 'confidence')
        
        if conf_metrics is not None:
            conf_report['confidence_metrics'] = conf_metrics
            self._save_calibration_plot(
                df, 
                'prediction', 
                'confidence', 
                'Confidence Calibration & Error Association (Final Prediction)', 
                'calibration_curve.png'
            )

        if has_pass2:
            pass1_conf_col = 'pass1_confidence' if 'pass1_confidence' in df.columns else 'confidence'
            pass1_conf_metrics = self._compute_confidence_metrics(df, 'pass1_prediction', pass1_conf_col)
            if pass1_conf_metrics is not None:
                conf_report['pass1_confidence_metrics'] = pass1_conf_metrics
                self._save_calibration_plot(
                    df, 
                    'pass1_prediction', 
                    pass1_conf_col, 
                    'Pass 1 Confidence Calibration (Initial VLM Pass)', 
                    'calibration_curve_pass1.png'
                )

        if conf_report:
            with open(os.path.join(self.run_dir, "confidence_metrics.txt"), "w") as f:
                f.write(json.dumps(conf_report, indent=4))
            
        # 5. Generate Confusion Matrix heatmaps
        self._save_confusion_matrix(df, 'prediction', 'Confusion Matrix (Final Prediction)', 'confusion_matrix.png')
        if has_pass2:
            self._save_confusion_matrix(df, 'pass1_prediction', 'Pass 1 Confusion Matrix (Initial VLM Pass)', 'confusion_matrix_pass1.png')
            self._save_confusion_matrix(df, 'prediction', 'Pass 2 Confusion Matrix (Refined VLM Pass)', 'confusion_matrix_pass2.png')

        # 6. Detailed Error Diagnosis and Reporting
        error_df = df[df['prediction'] == 'ERROR'] if 'prediction' in df.columns else pd.DataFrame()
        if not error_df.empty:
            errors_list = []
            for _, row in error_df.iterrows():
                errors_list.append({
                    "frame_name": str(row.get("frame_name", "UNKNOWN")),
                    "ground_truth": str(row.get("ground_truth", "UNKNOWN")),
                    "error_type": str(row.get("error_type", "UNKNOWN_ERROR")),
                    "error_message": str(row.get("error_message", "No detail message provided")),
                    "latency_ms": float(row.get("latency_ms", 0.0)) if not pd.isna(row.get("latency_ms")) else 0.0
                })

            # Save structured errors.json
            with open(os.path.join(self.run_dir, "errors.json"), "w", encoding="utf-8") as f:
                json.dump(errors_list, f, indent=4)

            # Generate human-readable error diagnosis summary
            breakdown_dict = report.get('error_breakdown', {}).get('by_type', {})
            total_err = len(errors_list)
            err_rate_pct = report.get('error_rate', 0.0) * 100

            summary_lines = [
                "=" * 80,
                "                       EXPERIMENT FAILURE & ERROR DIAGNOSIS",
                "=" * 80,
                f"Total Evaluated Samples : {len(df)}",
                f"Total Errors Recorded   : {total_err} (Error Rate: {err_rate_pct:.2f}%)",
                "",
                "--- ERROR BREAKDOWN BY CATEGORY ---"
            ]
            for cat, cnt in breakdown_dict.items():
                summary_lines.append(f"  - {cat:<25}: {cnt} frame(s)")

            summary_lines.append("")
            summary_lines.append("--- DETAILED FRAME FAILURE LOG ---")
            for idx, err in enumerate(errors_list, 1):
                summary_lines.append(
                    f"[{idx}] Frame: {err['frame_name']} | Ground Truth: {err['ground_truth']}\n"
                    f"    Type    : {err['error_type']}\n"
                    f"    Reason  : {err['error_message']}\n"
                )
            summary_lines.append("=" * 80)

            with open(os.path.join(self.run_dir, "errors_summary.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(summary_lines))


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Rerun evaluation from a predictions.json file.")
    parser.add_argument(
        "--run_dir", 
        type=str, 
        required=True, 
        help="The directory containing the predictions.json file."
    )
    args = parser.parse_args()

    json_path = os.path.join(args.run_dir, "predictions.json")
    if not os.path.exists(json_path):
        print(f"Error: Could not find {json_path}")
        sys.exit(1)

    with open(json_path, 'r') as f:
        predictions = json.load(f)

    print(f"Loaded {len(predictions)} predictions. Generating report...")
    
    evaluator = Evaluator(args.run_dir)
    evaluator.generate_report(predictions)
    
    print(f"Success! Updated metrics.txt, confidence_metrics.txt (if applicable), and confusion matrices saved to: {args.run_dir}")
