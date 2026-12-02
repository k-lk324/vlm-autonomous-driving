"""
src/core/evaluator.py

Backward-compatibility facade module. Re-exports Evaluator from src.core.evaluation.evaluator.
"""

from src.core.evaluation.evaluator import Evaluator

__all__ = ["Evaluator"]

if __name__ == "__main__":
    import argparse
    import sys
    import os
    import json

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