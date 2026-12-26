"""Follow-up to A: does LightGBM's histogram method explain why the recorded Airflow run was not reproduced exactly?

The method is chosen by a short timing test at the start of each training unless it is forced. Same inputs, seed and
versions as airflow_versions.py (pandas 2.3.3, LightGBM 4.6.0). The recorded run missed 1,278 frauds and blocked 96
normal transactions.
Usage: histogram_way.py <text|pandas2> <auto|col|row>
"""

import sys
import time

import numpy as np

from study.labels import load_labels, version_scores
from study.metrics import blocked_normal, missed
from study.periods import FINAL
from study.trust.versions import FOLDER, save, score_after_145, train_until_145

WAYS = {'auto': {}, 'col': {'force_col_wise': True}, 'row': {'force_row_wise': True}}

if __name__ == '__main__':
    inputs, way = sys.argv[1:]
    started = time.time()
    scores = score_after_145(train_until_145(inputs, 'lightgbm', verbosity=1, **WAYS[way]), inputs)
    name = f'way-{inputs}-{way}-42'
    save(name, scores)
    labels = load_labels()
    rows = FINAL.of(labels.day)
    fraud, final = labels.fraud[rows], version_scores(name)[rows]
    before = np.load(FOLDER / f'airflow-{inputs}-lightgbm-42.npy')
    print('RESULT', inputs, way, 'missed', missed(fraud, final), 'blocked normal', blocked_normal(fraud, final),
          'same as before', bool((before == scores).all()), 'largest gap', float(abs(before - scores).max()),
          round(time.time() - started), 's', flush=True)
