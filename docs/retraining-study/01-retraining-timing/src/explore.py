"""Exploratory tables for the write-up. Not used for the pre-registered decision; labelled as such in the document.

Reads result-<delay>.json, so analyze.py has to run first. Usage: explore.py [delay ...]
"""

import json
import sys

import numpy as np
from scipy.stats import spearmanr

from study import resample
from study.folders import OUT
from study.labels import load_labels
from study.periods import DELAYS, SEEDS, SIMULATED
from study.timing.policies import POLICIES, average_caught_by_day
from study.timing.replay import Replay

EXTRA_PAIRS = (('recall', 'every_4'), ('every_2', 'every_4'))  # policy pairs that the protocol did not list


def signal_table(pairs: list[dict]) -> dict:
    """How closely each signal follows the recall that an old model has already lost."""
    later = [pair for pair in pairs if pair['week'] > pair['model']]
    loss = np.array([pair['fresh_recall'] - pair['recall'] for pair in later])
    first_week = {pair['model']: pair['confirmed_recall_71'] for pair in later if pair['week'] == pair['model'] + 1}
    signals = {name: np.array([pair[name] for pair in later])
               for name in ('psi_amount', 'psi_score', 'psi_decision_band', 'feature_share')}
    signals['confirmed_recall_drop'] = np.array([first_week[pair['model']] - pair['confirmed_recall_71']
                                                 for pair in later])
    signals['weeks_since_training'] = np.array([pair['age'] for pair in later])
    return {'pairs': len(later),
            'signals': {name: {'spearman_with_loss': round(float(spearmanr(values, loss)[0]), 3),
                               'max': round(float(values.max()), 4), 'median': round(float(np.median(values)), 4)}
                        for name, values in signals.items()}}


def extra_differences(delay: int) -> dict[str, list[float]]:
    """Recall difference in percentage points with its 95% interval."""
    labels = load_labels()
    replays = [Replay.load(labels, delay, seed) for seed in SEEDS]
    fraud = labels.fraud_by_day(SIMULATED)
    draws = resample.day_draws(len(fraud))
    differences = {}
    for a, b in EXTRA_PAIRS:
        gain = average_caught_by_day(replays, POLICIES[a]) - average_caught_by_day(replays, POLICIES[b])
        resampled = gain[draws].sum(axis=1) / fraud[draws].sum(axis=1)
        differences[f'{a}-{b}'] = [round(float(value) * 100, 2) for value in
                                   (gain.sum() / fraud.sum(), resample.low(resampled), resample.high(resampled))]
    return differences


def explore(delay: int) -> dict:
    result = json.loads((OUT / f'result-{delay}.json').read_text())
    return {'delay': delay, **signal_table(result['pairs']), **extra_differences(delay)}


if __name__ == '__main__':
    for delay in [int(a) for a in sys.argv[1:]] or DELAYS:
        text = json.dumps(explore(delay), indent=1)
        print(text)
        (OUT / f'explore-{delay}.json').write_text(text)
