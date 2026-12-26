"""Experiment A: same data, settings and seeds; only the rule for customer keys with a missing part changes.

'missing' = pandas 3.1 (key stays empty), 'text' = pandas 2.3 (missing part becomes the text nan).
Usage: versions.py gold | versions.py train
"""

import sys
import time

from study.labels import load_silver
from study.periods import SEEDS, TRAIN_END
from study.project import features
from study.training import transform
from study.trust.versions import (FOLDER, KEY_RULES, VERSIONS, Version, customer_keys, save, score_after_145,
                                  train_until_145)


def build_inputs() -> None:
    silver = load_silver()
    for rule in KEY_RULES:
        with customer_keys(rule):
            X = transform(features.FeatureBuilder().fit(silver[silver.day <= TRAIN_END]), silver)
        save(rule, X)
        print(rule, X.shape, flush=True)


def train_version(version: Version) -> None:
    import joblib

    if (FOLDER / f'{version.scores_other_keys}.npy').exists():
        return
    started = time.time()
    model = train_until_145(version.rule, version.kind, version.seed)
    joblib.dump(model, FOLDER / f'{version.scores}.joblib')
    save(version.scores, score_after_145(model, version.rule))
    # Same model, but the serving side builds customer keys with the other rule (training-serving skew). Written last:
    # its presence means that this version is finished.
    save(version.scores_other_keys, score_after_145(model, version.other_rule))
    print(version.kind, version.rule, version.seed, round(time.time() - started), 's', flush=True)


def train_all() -> None:
    for version in sorted(VERSIONS, key=lambda version: SEEDS.index(version.seed)):  # one seed of every kind first
        train_version(version)


STAGES = {'gold': build_inputs, 'train': train_all}

if __name__ == '__main__':
    FOLDER.mkdir(exist_ok=True)
    STAGES[sys.argv[1]]()
