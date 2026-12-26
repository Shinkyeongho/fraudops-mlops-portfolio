"""A new model against the old one. The approval looks at the first three weeks; the next three show who was right.

To try another approval rule, add a row to RULES.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from study import resample
from study.labels import Labels
from study.periods import Window
from study.project import approve_checks, policy_metrics


@dataclass(frozen=True)
class Comparison:
    difference: float            # recall difference for the same number of reviews
    low: float                   # its 95% interval
    high: float
    team_failed: list[str]       # conditions of the team that the new model does not meet
    future_new: float            # recall in the following three weeks
    future_old: float


RULES: dict[str, Callable[[Comparison], bool]] = {
    'always': lambda result: True,
    'team': lambda result: not result.team_failed,
    'point': lambda result: result.difference > 0,
    'not_worse': lambda result: result.low > -.01,
    'better': lambda result: result.low > 0,
}


def decide(result: Comparison) -> dict[str, bool]:
    return {name: rule(result) for name, rule in RULES.items()}


def failed_conditions(fraud: np.ndarray, new: np.ndarray, old: np.ndarray) -> list[str]:
    """Names of the team conditions that the new model fails, as the project code reports them."""
    return [check['name'] for check in approve_checks(policy_metrics(fraud, new), policy_metrics(fraud, old))
            if not check['passed']]


def gate_window(end: int) -> Window:
    """The three weeks after the training period of the new model."""
    return Window(end + 1, end + 21)


def compare(labels: Labels, new: np.ndarray, old: np.ndarray, end: int) -> Comparison:
    """`end` is the last training day of the new model."""
    gate, future = gate_window(end), Window(end + 22, end + 42)
    a, b = labels.count(new, gate), labels.count(old, gate)
    gain, weights = a.caught - b.caught, resample.day_weights(gate.length)
    resampled = (weights @ gain) / (weights @ a.fraud)
    rows = gate.of(labels.day)
    return Comparison(difference=float(gain.sum() / a.fraud.sum()), low=resample.low(resampled),
                      high=resample.high(resampled),
                      team_failed=failed_conditions(labels.fraud[rows], new[rows], old[rows]),
                      future_new=labels.count(new, future).recall, future_old=labels.count(old, future).recall)
