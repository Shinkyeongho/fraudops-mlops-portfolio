"""Follow-up to A: how much does a model change when nothing changes? Same file, seed and versions, trained again.

Counts missed frauds (71), blocked normal transactions (81), recall for the same number of reviews (1,132) and the
team's approval, then compares the scores with the run stored earlier.
Usage: repeat_full.py <inputs> <lightgbm|xgboost> <number of this repeat> <stored earlier run>
"""

import json
import sys
import time

import numpy as np
import pandas as pd

from study.approval import approved
from study.labels import load_labels, v1_scores, version_scores
from study.metrics import blocked_normal, measure, missed
from study.periods import FINAL
from study.trust.versions import FOLDER, save, score_after_145, train_until_145


def describe(name: str) -> dict:
    labels = load_labels()
    rows = FINAL.of(labels.day)
    fraud, scores = labels.fraud[rows], version_scores(name)
    return {'missed': missed(fraud, scores[rows]), 'blocked_normal': blocked_normal(fraud, scores[rows]),
            'recall_top': round(labels.count(scores, FINAL).recall, 4),
            'approved': approved(measure(fraud, scores[rows]), measure(fraud, v1_scores()[rows]))}


if __name__ == '__main__':
    inputs, kind, number, stored = sys.argv[1:]
    started = time.time()
    again = f'again-{pd.__version__}-{inputs}-{kind}-{number}'
    save(again, score_after_145(train_until_145(inputs, kind), inputs))
    before, after = np.load(FOLDER / f'{stored}.npy'), np.load(FOLDER / f'{again}.npy')
    rows = FINAL.of(load_labels().day)
    print('RESULT', json.dumps({
        'pandas': pd.__version__, 'inputs': inputs, 'kind': kind, 'number': number, 'stored': describe(stored),
        'again': describe(again), 'v1_missed': missed(load_labels().fraud[rows], v1_scores()[rows]),
        'identical': bool((before == after).all()), 'largest_gap': round(float(abs(before - after).max()), 4),
        'seconds': round(time.time() - started)}), flush=True)
