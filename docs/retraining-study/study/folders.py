"""Where the project code, the data and the results are. Environment variables can move every folder.

By default everything is in the git-ignored work folder of this study; see RUN.md.
"""

import os
from pathlib import Path
import sys

WORK = Path(__file__).resolve().parents[1] / 'work'
PROJECT = Path(os.environ.get('FRAUDOPS_REPO', WORK / 'repo'))  # project code at commit cb70ab8, only read
RAW = Path(os.environ.get('IEEE_RAW', WORK / 'raw'))            # the two Kaggle files
OUT = Path(os.environ.get('EXP_OUT', WORK / 'out'))             # inputs, scores and results of topics 1 and 2
REPEAT = Path(os.environ.get('REPEAT_DIR', WORK / '03'))        # topic 3: code copies, database and runs


def use_code(root: Path) -> None:
    """Make the project modules of one copy importable."""
    sys.path[:0] = [str(root / 'ml'), str(root / 'airflow' / 'dags')]
