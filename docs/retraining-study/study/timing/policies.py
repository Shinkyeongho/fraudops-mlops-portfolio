"""Rules that decide each week whether to train again.

A rule sees the replay, the serving model j and the week k that is about to start. To try another rule, add a row to
POLICIES; the comparison picks it up.
"""

from collections.abc import Callable

import numpy as np

from study.periods import WEEKS
from study.project import PSI_CAUTION, RETRAIN_MIN_NEW_FRAUD, RETRAIN_MIN_NEW_LABELS
from study.timing.replay import Replay

Policy = Callable[[Replay, int, int], bool]
DRIFTED_INPUT_SHARE = 0.5       # Evidently default drift_share
RECALL_DROP = 0.05


def never(replay: Replay, j: int, k: int) -> bool:
    return False


def every(weeks: int) -> Policy:
    return lambda replay, j, k: k % weeks == 0


def enough_new_labels(replay: Replay, j: int, k: int) -> bool:
    """The rule of the retraining DAG."""
    day, fraud = replay.labels.day, replay.labels.fraud
    new = (day > replay.cut[j]) & (day <= replay.cut[k])
    return new.sum() >= RETRAIN_MIN_NEW_LABELS and fraud[day <= replay.cut[k]].sum() >= RETRAIN_MIN_NEW_FRAUD


def drift_warning(replay: Replay, j: int, k: int) -> bool:
    """One of the three PSI values of the monitor DAG reached the caution level."""
    return max(replay.psi_signals(j, k).values()) >= PSI_CAUTION


def drifted_inputs(replay: Replay, j: int, k: int) -> bool:
    return replay.drifted_input_share(j, k) >= DRIFTED_INPUT_SHARE


def recall_dropped(replay: Replay, j: int, k: int) -> bool:
    """The first confirmed week of model j is known when week j + 1 starts."""
    return k > j + 1 and replay.confirmed_recall(j, j + 1) - replay.confirmed_recall(j, k) >= RECALL_DROP


POLICIES: dict[str, Policy] = {
    'none': never,
    'every_4': every(4),
    'every_2': every(2),
    'labels': enough_new_labels,
    'psi': drift_warning,
    'feature_psi': drifted_inputs,
    'recall': recall_dropped,
}


def schedule(replay: Replay, policy: Policy) -> list[int]:
    """Model that serves each week. Model 0 is in use when the simulation starts."""
    use = [0]
    for k in range(1, WEEKS):
        use.append(k if policy(replay, use[-1], k) else use[-1])
    return use


def average_caught_by_day(replays: list[Replay], policy: Policy) -> np.ndarray:
    """Frauds found on each simulated day, averaged over the seeds."""
    return np.mean([replay.caught_by_day(schedule(replay, policy)) for replay in replays], axis=0)
