"""What a set of scores achieves on transactions with known labels."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score

AUTH, BLOCK = .71, .81          # score policy: additional authentication from 71 points, block from 81
REVIEWS = 1132                  # transactions v1 sent to authentication or block on days 162-182
ALERT_RATE = REVIEWS / 58731    # the same as a share of the transactions of those days


def most_suspicious(scores: np.ndarray, count: int) -> np.ndarray:
    """Mask of the `count` highest scores. Equal scores keep their time order."""
    top = np.zeros(len(scores), bool)
    top[np.argsort(-scores, kind='stable')[:count]] = True
    return top


def alerts(scores: np.ndarray) -> np.ndarray:
    """Mask of the transactions to review: the same share of a period that v1 sent on days 162-182."""
    return most_suspicious(scores, round(ALERT_RATE * len(scores)))


def average_precision(fraud: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(fraud, scores))


@dataclass(frozen=True)
class Outcome:
    """The figures an approval looks at. Single numbers, or one array entry per bootstrap resample."""
    ap: float | np.ndarray
    recall_71: float | np.ndarray
    recall_81: float | np.ndarray
    precision_81: float | np.ndarray
    blocked: float | np.ndarray


def measure(fraud: np.ndarray, scores: np.ndarray, auth: float = AUTH, block: float = BLOCK) -> Outcome:
    sent, blocked = scores >= auth, scores >= block
    return Outcome(ap=average_precision(fraud, scores), recall_71=(sent & fraud).sum() / fraud.sum(),
                   recall_81=(blocked & fraud).sum() / fraud.sum(),
                   precision_81=(blocked & fraud).sum() / max(blocked.sum(), 1), blocked=int(blocked.sum()))


def missed(fraud: np.ndarray, scores: np.ndarray, auth: float = AUTH) -> int:
    """Frauds that would pass without additional authentication."""
    return int((fraud & (scores < auth)).sum())


def blocked_normal(fraud: np.ndarray, scores: np.ndarray, block: float = BLOCK) -> int:
    return int((~fraud & (scores >= block)).sum())


@dataclass(frozen=True)
class DailyCounts:
    """Transactions per day of one window."""
    rows: np.ndarray
    fraud: np.ndarray
    caught: np.ndarray           # frauds among the highest 1.93% of the window
    auth_caught: np.ndarray      # frauds from 71 points
    block_caught: np.ndarray     # frauds from 81 points
    blocked: np.ndarray          # all transactions from 81 points
    blocked_normal: np.ndarray

    @property
    def recall(self) -> float:
        """Share of fraud found when as many transactions are reviewed as v1 sent."""
        return float(self.caught.sum() / self.fraud.sum())


def count_by_day(scores: np.ndarray, fraud: np.ndarray, day: np.ndarray, days: int) -> DailyCounts:
    """`day` counts from 0 inside the window."""
    top = alerts(scores)
    auth, block = scores >= AUTH, scores >= BLOCK

    def per_day(mask):
        return np.bincount(day[mask], minlength=days)

    return DailyCounts(rows=np.bincount(day, minlength=days), fraud=per_day(fraud), caught=per_day(top & fraud),
                       auth_caught=per_day(auth & fraud), block_caught=per_day(block & fraud), blocked=per_day(block),
                       blocked_normal=per_day(block & ~fraud))
