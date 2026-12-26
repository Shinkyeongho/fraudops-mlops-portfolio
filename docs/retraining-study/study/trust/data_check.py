"""What a check that never looks at model scores can see in a training batch."""

from dataclasses import dataclass

import numpy as np

from study.labels import load_labels
from study.training import input_info
from study.trust.faults import Batch

M_COLUMNS = tuple(f'M{i}' for i in range(1, 10))


@dataclass(frozen=True)
class Profile:
    rows: int
    recent_rate: float           # fraud rate of the last 28 days
    before_rate: float | None    # and of the days before, if there are any
    filled: np.ndarray           # share of known values per input


def filled_share(X: np.ndarray, names: list[str]) -> np.ndarray:
    """Encoded categories store a missing value as -1, the other inputs as NaN."""
    known = set(names)
    encoded = [name in M_COLUMNS or f'{name}_freq' in known for name in names]
    return np.array([np.mean(np.nan_to_num(X[:, j], nan=-1) != -1) if encoded[j] else 1 - np.isnan(X[:, j]).mean()
                     for j in range(len(names))])


def profile(batch: Batch, end: int) -> Profile:
    labels = load_labels()
    day = labels.day[:labels.rows_until(end)][-len(batch.y):]
    recent, before = batch.y[day > end - 28], batch.y[day <= end - 28]
    return Profile(len(batch.y), float(recent.mean()), float(before.mean()) if len(before) else None,
                   filled_share(batch.X, input_info(end)['features']))


def reasons_to_stop(now: Profile, previous: Profile) -> list[str]:
    """Compare a batch with the one before it. An empty list means that training may go on."""
    reasons = []
    if now.rows < .8 * previous.rows:
        reasons.append('rows')
    if now.before_rate is not None and now.recent_rate < .5 * now.before_rate:
        reasons.append('recent_fraud_rate')
    emptied = int(((previous.filled > 0) & (now.filled < .5 * previous.filled)).sum())
    if emptied:
        reasons.append(f'empty_columns:{emptied}')
    return reasons
