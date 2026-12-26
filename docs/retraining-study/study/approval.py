"""The five conditions of the team that a new model has to meet.

Each condition is one row of CONDITIONS, so the same table serves one comparison and 10,000 resampled comparisons.
The limits come from the project code.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from study.metrics import Outcome
from study.project import (APPROVE_MAX_BLOCK_RATE_CHANGE, APPROVE_MAX_PRECISION_DROP, APPROVE_MAX_RECALL_DROP,
                           APPROVE_MIN_PR_AUC_GAIN)


@dataclass(frozen=True)
class Condition:
    name: str
    change: Callable[[Outcome, Outcome], float | np.ndarray]  # from the old model to the new one
    accept: Callable[[float | np.ndarray], bool | np.ndarray]


# Both models are measured on the same transactions, so the change in blocked transactions is the change in their share.
CONDITIONS = (
    Condition('ap_gain', lambda new, old: new.ap - old.ap, lambda change: change >= APPROVE_MIN_PR_AUC_GAIN),
    Condition('recall_81', lambda new, old: new.recall_81 - old.recall_81,
              lambda change: change >= -APPROVE_MAX_RECALL_DROP),
    Condition('recall_71', lambda new, old: new.recall_71 - old.recall_71,
              lambda change: change >= -APPROVE_MAX_RECALL_DROP),
    Condition('precision_81', lambda new, old: new.precision_81 - old.precision_81,
              lambda change: change >= -APPROVE_MAX_PRECISION_DROP),
    Condition('block_rate', lambda new, old: np.abs(new.blocked / old.blocked - 1),
              lambda change: change <= APPROVE_MAX_BLOCK_RATE_CHANGE),
)


def check(new: Outcome, old: Outcome) -> dict[str, bool]:
    """Which conditions the new model meets."""
    return {condition.name: bool(condition.accept(condition.change(new, old))) for condition in CONDITIONS}


def approved(new: Outcome, old: Outcome) -> bool:
    return all(check(new, old).values())
