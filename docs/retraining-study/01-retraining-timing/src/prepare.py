"""Stage 1: for every training cutoff, fit the team FeatureBuilder on days 1..cutoff and store all days as float32.

Also stores what a feature-drift monitor would have seen: PSI of each of the 470 inputs per week, and how
many transactions belong to a customer key (uid) that the training period contained.

Usage: prepare.py [cutoff ...]. Finished cutoffs are skipped.
"""

import sys
import time

import numpy as np

from study.labels import load_silver, save_labels
from study.periods import DELAYS, WEEKS, Window, all_cutoffs, cutoff, week, week_start
from study.project import bin_edges, features
from study.training import info_path, save_inputs, transform

LAST_DAY = 182


def with_missing(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share per bin with half a count added; missing values are one extra bin."""
    missing = np.isnan(values)
    counts = np.r_[np.histogram(values[~missing], bins=edges)[0], missing.sum()]
    return (counts + .5) / (counts.sum() + .5 * len(counts))


def feature_psi(base: np.ndarray, current: np.ndarray) -> list[float]:
    """Per column, with the formula of the monitor DAG (deciles of the base period)."""
    values = []
    for before, now in zip(base.T, current.T):
        known = before[~np.isnan(before)]
        edges = bin_edges(known) if len(known) else np.array([-np.inf, np.inf])
        b, c = with_missing(before, edges), with_missing(now, edges)
        values.append(float(np.sum((c - b) * np.log(c / b))))
    return values


def weekly_psi(X: np.ndarray, days: np.ndarray, end: int, delay: int) -> dict[int, list[float]] | None:
    """Drift before each later week for the model that starts `delay` days after `end`. None if no week starts then."""
    age = end - cutoff(0, delay)
    first = age // 7
    if age % 7 or not 0 <= first < WEEKS:
        return None
    base = X[Window(end + 1, week_start(first) - 1).of(days)]
    return {k: feature_psi(base, X[week(k - 1).of(days)]) for k in range(first + 1, WEEKS)}


def prepare(table, days: np.ndarray, end: int) -> tuple[int, int]:
    builder = features.FeatureBuilder().fit(table[table.day <= end])
    X = transform(builder, table)
    known = ~np.isnan(X[:, builder.feature_names.index('uid_count')])
    drift = {str(delay): weekly_psi(X, days, end, delay) for delay in DELAYS}
    save_inputs(end, X, {
        'cutoff': end, 'features': builder.feature_names,
        'psi': {delay: weeks for delay, weeks in drift.items() if weeks is not None},
        'known_customer_share_by_day': {d: float(known[days == d].mean()) for d in range(end + 1, LAST_DAY + 1)}})
    return X.shape


def main(cutoffs: list[int]) -> None:
    table = load_silver()
    days = table.day.to_numpy()
    if (np.diff(days) < 0).any():
        raise ValueError('Rows must be in time order')
    save_labels(table)
    for end in cutoffs:
        if info_path(end).exists():
            continue
        started = time.time()
        print(end, prepare(table, days, end), round(time.time() - started, 1), 's', flush=True)


if __name__ == '__main__':
    # Days 101 and 145 are the two models the team published; check_reproduction.py compares them.
    main([int(a) for a in sys.argv[1:]] or [*all_cutoffs(), 101, 145])
