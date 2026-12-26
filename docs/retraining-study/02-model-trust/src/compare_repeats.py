"""How far apart are LightGBM models trained on the same file with the same seed?

Largest score difference between every pair of runs, so that runs giving the same model can be grouped. Also the team
approval of each run. Usage: compare_repeats.py <text|pandas2|missing>
"""

import itertools
import sys

import numpy as np

from study.approval import check
from study.labels import load_labels, v1_scores, version_scores
from study.metrics import blocked_normal, measure, missed
from study.periods import FINAL
from study.trust.versions import FOLDER


def find_runs(inputs: str) -> list[str]:
    """Every stored run that was trained on these inputs."""
    first = [f'lightgbm-{inputs}-42', f'airflow-{inputs}-lightgbm-42']
    repeats = sorted(path.stem for pattern in (f'way-{inputs}-*.npy', f'again-*-{inputs}-lightgbm-*.npy')
                     for path in FOLDER.glob(pattern))
    return [name for name in [*first, *repeats] if (FOLDER / f'{name}.npy').exists()]


if __name__ == '__main__':
    runs = {name: np.load(FOLDER / f'{name}.npy') for name in find_runs(sys.argv[1])}
    labels = load_labels()
    rows = FINAL.of(labels.day)
    fraud = labels.fraud[rows]
    v1 = measure(fraud, v1_scores()[rows])
    for name in runs:
        scores = version_scores(name)[rows]
        checks = check(measure(fraud, scores), v1)
        print(name, 'missed', missed(fraud, scores), 'blocked normal', blocked_normal(fraud, scores),
              'approved' if all(checks.values()) else 'refused', list(checks.values()))
    for a, b in itertools.combinations(runs, 2):
        gap = abs(runs[a] - runs[b])
        print(f'{a} | {b} | largest {gap.max():.6f} | mean {gap.mean():.6f}')
