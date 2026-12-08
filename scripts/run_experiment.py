"""Run the labeling step from the existing script entry point."""

import sys
from pathlib import Path

# Support `python scripts/run_experiment.py` as well as module execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.run_labeling import main


if __name__ == "__main__":
    main()
