"""Transactions in time order: their labels, the cleaned table and the scores that were saved for them."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from study.folders import OUT, RAW
from study.metrics import DailyCounts, count_by_day
from study.periods import TRAIN_END, Window


@dataclass(frozen=True)
class Labels:
    day: np.ndarray
    fraud: np.ndarray            # True or False
    amount: np.ndarray

    def rows_until(self, end: int) -> int:
        """Number of transactions up to and including one day. The rows are in time order."""
        return int((self.day <= end).sum())

    def align(self, saved: np.ndarray, end: int) -> np.ndarray:
        """Saved scores start on the day after the training period. Put them next to all transactions."""
        full = np.full(len(self.day), np.nan)
        full[self.day > end] = saved
        return full

    def fraud_by_day(self, window: Window) -> np.ndarray:
        return np.bincount(self.day[window.of(self.day) & self.fraud] - window.first, minlength=window.length)

    def count(self, scores: np.ndarray, window: Window) -> DailyCounts:
        rows = np.flatnonzero(window.of(self.day))
        return count_by_day(scores[rows], self.fraud[rows], self.day[rows] - window.first, window.length)


@cache
def load_labels() -> Labels:
    data = np.load(OUT / 'labels.npz')
    return Labels(data['day'].astype(int), data['fraud'].astype(bool), data['amount'])


def save_labels(silver) -> None:
    np.savez(OUT / 'labels.npz', day=silver.day.to_numpy(), fraud=silver.isFraud.to_numpy().astype(np.int8),
             amount=silver.TransactionAmt.to_numpy(dtype=np.float64), transaction_id=silver.TransactionID.to_numpy())


def load_silver():
    """The cleaned table of the team code. Built once from the two Kaggle files."""
    import pandas as pd

    path = OUT / 'silver.parquet'
    if path.exists():
        return pd.read_parquet(path)
    from study.project import silver

    table = silver.build(pd.read_csv(RAW / 'train_transaction.csv', low_memory=False),
                         pd.read_csv(RAW / 'train_identity.csv', low_memory=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def candidate_path(cutoff: int, seed: int) -> Path:
    return OUT / 'scores' / f'candidate-{cutoff}-{seed}.npy'


def candidate_scores(cutoff: int, seed: int) -> np.ndarray:
    return load_labels().align(np.load(candidate_path(cutoff, seed)), cutoff)


def v1_scores() -> np.ndarray:
    """The serving model of the team, trained again up to day 101."""
    return load_labels().align(np.load(OUT / 'scores' / 'v1-101-42.npy'), 101)


def version_scores(name: str) -> np.ndarray:
    """Scores of a model of topic 2 that was trained up to day 145."""
    return load_labels().align(np.load(OUT / 'versions' / f'{name}.npy'), TRAIN_END)
