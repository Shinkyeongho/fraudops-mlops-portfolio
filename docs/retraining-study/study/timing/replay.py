"""What every weekly model would have achieved, and what a monitor would have seen before each week.

Week k (0..12) starts on day 91 + 7k. Model j is the one trained when week j starts, on every transaction whose label is
confirmed then. A schedule says which model j <= k serves week k.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from study.labels import Labels, candidate_scores
from study.metrics import AUTH, DailyCounts, alerts, average_precision
from study.periods import WEEKS, Window, cutoff, week, week_start
from study.project import DEFAULT_MINIMUM_RECALL_FRAUD, DEFAULT_MINIMUM_ROWS, PSI_CAUTION, band_edges, psi
from study.training import input_info

POINTS = {'signal': 51, 'auth': 71, 'block': 81}


@dataclass(frozen=True)
class Cell:
    """One model in one week."""
    counts: DailyCounts
    caught_amount: float
    ap: float


@dataclass(frozen=True)
class Replay:
    """All weekly models of one seed under one label delay."""
    labels: Labels
    delay: int
    cut: list[int]               # last training day of each model
    scores: list[np.ndarray]     # of each model, next to all transactions

    @classmethod
    def load(cls, labels: Labels, delay: int, seed: int) -> 'Replay':
        cut = [cutoff(k, delay) for k in range(WEEKS)]
        return cls(labels, delay, cut, [candidate_scores(end, seed) for end in cut])

    @cached_property
    def cells(self) -> dict[tuple[int, int], Cell]:
        return {(j, k): self._cell(j, k) for j in range(WEEKS) for k in range(j, WEEKS)}

    @cached_property
    def feature_psi(self) -> list[dict[str, list[float]]]:
        """Per model: PSI of every input, by week."""
        return [input_info(end)['psi'][str(self.delay)] for end in self.cut]

    def _cell(self, j: int, k: int) -> Cell:
        rows = np.flatnonzero(week(k).of(self.labels.day))
        scores, fraud = self.scores[j][rows], self.labels.fraud[rows]
        return Cell(self.labels.count(self.scores[j], week(k)),
                    float(self.labels.amount[rows][alerts(scores) & fraud].sum()), average_precision(fraud, scores))

    def psi_signals(self, j: int, k: int) -> dict[str, float]:
        """The three PSI values of the monitor DAG when week k starts and model j is serving."""
        base = Window(self.cut[j] + 1, week_start(j) - 1).of(self.labels.day)
        current = week(k - 1).of(self.labels.day)
        if min(base.sum(), current.sum()) < DEFAULT_MINIMUM_ROWS:
            raise ValueError(f'Too few transactions to compare weeks: model {j}, week {k}')
        scores, amount = self.scores[j], self.labels.amount
        return {'amount': psi(amount[base], amount[current]), 'score': psi(scores[base], scores[current]),
                'decision_band': psi(scores[base], scores[current], band_edges(POINTS))}

    def drifted_input_share(self, j: int, k: int) -> float:
        """Share of the inputs of model j whose PSI reached the caution level when week k starts."""
        return float(np.mean(np.array(self.feature_psi[j][str(k)]) >= PSI_CAUTION))

    def confirmed_recall(self, j: int, k: int) -> float:
        """71-point recall of model j in the last seven confirmed days when week k starts."""
        last = Window(self.cut[k] - 6, self.cut[k])
        frauds = last.of(self.labels.day) & self.labels.fraud
        if last.first <= self.cut[j] or frauds.sum() < DEFAULT_MINIMUM_RECALL_FRAUD:
            raise ValueError(f'No confirmed week for model {j} when week {k} starts')
        return float((self.scores[j][frauds] >= AUTH).mean())

    def caught_by_day(self, schedule: list[int]) -> np.ndarray:
        """Frauds found per day when `schedule` decides which model serves each week."""
        return np.concatenate([self.cells[j, k].counts.caught for k, j in enumerate(schedule)])
