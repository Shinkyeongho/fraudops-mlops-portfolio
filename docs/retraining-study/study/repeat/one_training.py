"""Train once on the training file of the first request that the unchanged DAG handled.

The hash of the scores shows whether two trainings gave the same model. LightGBM reports on its own output which way of
building histograms it chose; to read that, repeat_training.py runs this module as a separate process.
Usage: python -m study.repeat.one_training '<settings as JSON>'
"""

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

from study.folders import use_code
from study.metrics import missed
from study.repeat import CHANGED_COPY, RUN
from study.training import class_weight, fraud_score

HISTOGRAM_WAYS = {'auto': {}, 'col': {'force_col_wise': True}, 'row': {'force_row_wise': True}}


def first_snapshot() -> Path:
    requests = (RUN / 'repeat-original/service-requests').glob('*/status.json')
    return min(requests, key=lambda path: json.loads(path.read_text())['request_id']).parent / 'snapshot'


def train_once(**settings) -> tuple[str, int]:
    """Hash of the validation scores and the number of frauds below 71 points."""
    use_code(CHANGED_COPY)
    from training.candidates import make_candidate

    snapshot = first_snapshot()
    names = json.loads((snapshot / 'feature_list.json').read_text())
    train, validation = (pd.read_parquet(snapshot / f'{part}.parquet') for part in ('train', 'validation'))
    for frame in (train, validation):
        frame[names] = frame[names].replace([float('inf'), float('-inf')], float('nan'))
    y = train.isFraud.to_numpy(dtype=int)
    model = make_candidate('lightgbm', class_weight(y)).set_params(**settings).fit(train[names], y)
    scores = fraud_score(model, validation[names])
    return hashlib.sha256(scores.tobytes()).hexdigest()[:12], missed(validation.isFraud.to_numpy() == 1, scores)


if __name__ == '__main__':
    digest, count = train_once(**json.loads(sys.argv[1]))
    print('RESULT', json.dumps({'scores': digest, 'missed_71': count}))
