"""Experiment D: train deliberately broken candidates, then ask each approval rule whether it stops them.

Usage: faults.py inputs | faults.py train | faults.py judge
"""

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

import numpy as np

from study.folders import OUT
from study.labels import candidate_scores, load_labels, load_silver
from study.periods import SEEDS
from study.project import features
from study.training import fraud_score, input_info, train, transform
from study.trust import faults
from study.trust.data_check import profile, reasons_to_stop
from study.trust.faults import BATCHES, CUTOFFS, FAULTS, GAP, HEALTHY
from study.trust.pairs import compare, decide

WORKERS = 4


def build_partial_inputs() -> None:
    """The partial load also changes the preprocessing statistics, so its matrix is built from scratch."""
    silver = load_silver()
    for end in CUTOFFS:
        loaded = silver[silver.day > end - faults.LOADED_DAYS]
        builder = features.FeatureBuilder().fit(loaded[loaded.day <= end])
        if builder.feature_names != input_info(end)['features']:
            raise ValueError('Column order changed')
        X = transform(builder, loaded)
        np.save(faults.partial_path(end), X)
        print(end, X.shape, flush=True)


def fit(job: tuple[str, int, int]) -> tuple[tuple[str, int, int], float]:
    fault, end, seed = job
    target = faults.scores_path(fault, end, seed)
    if target.exists():
        return job, 0
    batch = FAULTS[fault](end)
    started = time.time()
    model = train('lightgbm', batch.X, batch.y, seed, n_jobs=1)
    np.save(target, fraud_score(model, batch.later))
    return job, time.time() - started


def train_all() -> None:
    jobs = [(fault, end, seed) for seed in SEEDS for fault in FAULTS for end in CUTOFFS]
    with ProcessPoolExecutor(WORKERS) as pool:
        for job, seconds in pool.map(fit, jobs):
            print(*job, round(seconds), 's', flush=True)


def judge_model(fault: str, end: int, seed: int, data_reasons: list[str]) -> dict:
    result = compare(load_labels(), faults.fault_scores(fault, end, seed), candidate_scores(end - GAP, seed), end)
    return {'fault': fault, 'cutoff': end, 'seed': seed, 'gate_difference': result.difference, 'low': result.low,
            **decide(result), 'data_check': not data_reasons, 'data_reasons': data_reasons,
            'team_failed': result.team_failed, 'future_new': result.future_new, 'future_old': result.future_old}


def show(rows: list[dict]) -> None:
    for fault in BATCHES:
        part = [row for row in rows if row['fault'] == fault]
        print(fault, 'new', round(np.mean([row['future_new'] for row in part]), 4),
              'old', round(np.mean([row['future_old'] for row in part]), 4),
              'worse than old', sum(row['future_new'] < row['future_old'] for row in part), '/', len(part),
              {rule: sum(not row[rule] for row in part)
               for rule in ('team', 'point', 'not_worse', 'better', 'data_check')},
              sorted({str(row['data_reasons']) for row in part}))


def judge() -> None:
    rows = []
    for end in CUTOFFS:
        previous = profile(BATCHES[HEALTHY](end - GAP), end - GAP)
        for fault, load_batch in BATCHES.items():
            reasons = reasons_to_stop(profile(load_batch(end), end), previous)
            rows += [judge_model(fault, end, seed, reasons) for seed in SEEDS]
        print(end, 'done', flush=True)
    (OUT / 'faults.json').write_text(json.dumps(rows, indent=1))
    show(rows)


STAGES = {'inputs': build_partial_inputs, 'train': train_all, 'judge': judge}

if __name__ == '__main__':
    faults.FOLDER.mkdir(exist_ok=True)
    STAGES[sys.argv[1]]()
