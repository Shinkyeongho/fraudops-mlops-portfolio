"""Stage 2: train the team LightGBM candidate for every cutoff and seed, and score every later day.

Four workers with one thread each finish sooner than one model with four threads. Finished models are skipped,
so the script can be stopped and started again. Usage: train.py [number of models]
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import sys
import time

import numpy as np

from study.folders import OUT
from study.labels import load_labels
from study.periods import SEEDS, WEEKS, all_cutoffs, cutoff
from study.project import make_candidate
from study.training import class_weight, fraud_score, info_path, load_inputs

WORKERS = 4


def v1(weight: float, seed: int):
    """Settings of the serving model of the team, only for the reproduction check."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=127, max_depth=-1, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.5, min_child_samples=50, scale_pos_weight=weight,
                          random_state=seed, verbose=-1)


MODELS = {'candidate': partial(make_candidate, 'lightgbm'), 'v1': v1}


def wait_for_inputs(end: int) -> np.ndarray:
    """prepare.py may still be running."""
    while not info_path(end).exists():
        time.sleep(5)
    return load_inputs(end)


def fit(job: tuple[str, int, int]) -> tuple[tuple[str, int, int], float]:
    kind, end, seed = job
    name = f'{kind}-{end}-{seed}'
    target = OUT / 'scores' / f'{name}.npy'
    if target.exists():
        return job, 0
    labels = load_labels()
    X, n = wait_for_inputs(end), labels.rows_until(end)
    y = labels.fraud[:n].astype(int)
    model = MODELS[kind](class_weight(y), seed)
    model.set_params(n_jobs=1)
    started = time.time()
    model.fit(X[:n], y)
    seconds = time.time() - started
    model.booster_.save_model(str(OUT / 'models' / f'{name}.txt'))
    (OUT / 'fit' / f'{name}.json').write_text(json.dumps(
        {'kind': kind, 'cutoff': end, 'seed': seed, 'rows': n, 'fraud': int(y.sum()), 'seconds': round(seconds, 1),
         'params': model.get_params(), 'gain': model.booster_.feature_importance('gain').tolist()}, default=str))
    np.save(target, fraud_score(model, X[n:]))  # written last: its presence means that the model is finished
    return job, seconds


def all_jobs() -> list[tuple[str, int, int]]:
    """The two published models first, then the main label delay, then the rest."""
    main_cuts = [cutoff(k, 28) for k in range(WEEKS)]
    rest = [end for end in all_cutoffs() if end not in main_cuts]
    return [('v1', 101, 42), ('candidate', 145, 42),
            *(('candidate', end, seed) for group in (main_cuts, rest) for end in group for seed in SEEDS)]


if __name__ == '__main__':
    for folder in ('scores', 'models', 'fit'):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with ProcessPoolExecutor(WORKERS) as pool:
        for job, seconds in pool.map(fit, all_jobs()[:limit]):
            print(*job, round(seconds), 's', flush=True)
