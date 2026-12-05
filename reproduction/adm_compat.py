"""Run the upstream ADM evaluator with the NumPy 1.24+ boolean type."""
from pathlib import Path
import runpy
import sys

import numpy as np


if __name__ == "__main__":
    # The upstream precision/recall path still references the removed alias.
    if "bool" not in vars(np):
        np.bool = np.bool_
    evaluator = Path(__file__).resolve().parent / "sources/guided-diffusion/evaluations/evaluator.py"
    sys.argv[0] = str(evaluator)
    runpy.run_path(str(evaluator), run_name="__main__")
