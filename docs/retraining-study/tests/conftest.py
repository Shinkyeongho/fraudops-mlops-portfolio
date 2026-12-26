"""The tests need the project code at commit cb70ab8 (see RUN.md) but neither the Kaggle data nor a trained model."""

from pathlib import Path
import sys

import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDY), str(STUDY / '01-retraining-timing/src')]

from study.folders import PROJECT  # noqa: E402

if not (PROJECT / 'ml/config.py').exists():
    pytest.exit(f'No project code in {PROJECT}. RUN.md, step 1, puts it there.', returncode=2)
