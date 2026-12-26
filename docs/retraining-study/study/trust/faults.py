"""Experiment D: training batches as a broken pipeline would have delivered them.

To try another fault, write a function that returns its Batch and add it to FAULTS.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from study.folders import OUT
from study.labels import candidate_scores, load_labels
from study.training import input_info, load_inputs

FOLDER = OUT / 'faults'
HEALTHY = 'healthy'
CUTOFFS, GAP = (90, 111, 132), 28    # last training days of the broken models; the old model is 28 days older
LOADED_DAYS = 14


@dataclass(frozen=True)
class Batch:
    X: np.ndarray
    y: np.ndarray                # 0 or 1
    later: np.ndarray            # inputs of the transactions after the training period


def healthy(end: int) -> Batch:
    labels, X = load_labels(), load_inputs(end)
    n = labels.rows_until(end)
    return Batch(X[:n], labels.fraud[:n].astype(int), X[n:])


def unconfirmed_labels(end: int) -> Batch:
    """The last 28 days are trained on before their labels arrive, so every fraud in them counts as normal."""
    batch = healthy(end)
    batch.y[load_labels().day[:len(batch.y)] > end - 28] = 0
    return batch


def partial_path(end: int):
    return FOLDER / f'partial-{end}.npy'


def partial_load(end: int) -> Batch:
    """Only the last 14 days were loaded. The preprocessing statistics are built from these days, too."""
    X = np.load(partial_path(end), mmap_mode='r')  # starts with the first loaded day
    labels = load_labels()
    loaded = (labels.day > end - LOADED_DAYS) & (labels.day <= end)
    n = int(loaded.sum())
    return Batch(X[:n], labels.fraud[loaded].astype(int), X[n:])


def identity_columns(names: list[str]) -> list[int]:
    return [j for j, name in enumerate(names) if name.startswith(('id_', 'Device')) or name == 'has_identity']


def identity_missing(end: int) -> Batch:
    """The identity file did not arrive, so every row looks like one that never had identity data."""
    batch, names = healthy(end), input_info(end)['features']
    X, columns = np.array(batch.X), identity_columns(names)
    empty = X[np.flatnonzero(X[:, names.index('has_identity')] == 0)[0]]
    X[:, columns] = empty[columns]
    return Batch(X, batch.y, batch.later)


FAULTS: dict[str, Callable[[int], Batch]] = {
    'unconfirmed_labels': unconfirmed_labels,
    'partial_load': partial_load,
    'identity_missing': identity_missing,
}
BATCHES = {HEALTHY: healthy, **FAULTS}


def scores_path(fault: str, end: int, seed: int):
    return FOLDER / f'{fault}-{end}-{seed}.npy'


def fault_scores(fault: str, end: int, seed: int) -> np.ndarray:
    if fault == HEALTHY:
        return candidate_scores(end, seed)
    return load_labels().align(np.load(scores_path(fault, end, seed)), end)
