"""
scripts/run_experiments.py

Execution script for Section 4.1 Offline Experiments suite.
Triggers parameter sweep / queue runner sequentially across experiments 4.1.1 through 4.1.6.
"""

import sys
import os

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.parameter_sweep import run_sweep


def main():
    # If no experiment file specified, default to experiments/experiments.yaml
    if "-e" not in sys.argv and "--experiments" not in sys.argv and "--help" not in sys.argv and "-h" not in sys.argv:
        sys.argv[1:1] = ["-e", "experiments/experiments.yaml"]

    run_sweep()


if __name__ == "__main__":
    main()
