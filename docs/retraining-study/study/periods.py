"""The simulated calendar. Day numbers are those of the IEEE-CIS data (1-182)."""

from dataclasses import dataclass

import numpy as np

START = 91                      # first simulated operating day
WEEKS = 13                      # 91-97, ..., 175-181 (day 182 is an incomplete week and is not used)
DELAYS = (28, 14, 56)           # days until a label is confirmed (4, 2, 8 weeks); 28 is the main setting
SEEDS = (42, 11, 101)           # same seeds as the team tuning experiment


@dataclass(frozen=True)
class Window:
    """Days first..last, both included."""
    first: int
    last: int

    @property
    def length(self) -> int:
        return self.last - self.first + 1

    def of(self, day: np.ndarray) -> np.ndarray:
        """Mask of the transactions inside the window."""
        return (day >= self.first) & (day <= self.last)


# SIMULATED holds the 13 weeks. The rest is the split the team agreed on: training up to day 145, then selection,
# then the final comparison.
SIMULATED = Window(START, START + 7 * WEEKS - 1)
TRAIN_END = 145
SELECTION, FINAL = Window(146, 161), Window(162, 182)


def week_start(k: int) -> int:
    return START + 7 * k


def week(k: int) -> Window:
    return Window(week_start(k), week_start(k) + 6)


def cutoff(k: int, delay: int) -> int:
    """Last transaction day whose label is confirmed when week k starts."""
    return week_start(k) - 1 - delay


def all_cutoffs() -> list[int]:
    return sorted({cutoff(k, delay) for delay in DELAYS for k in range(WEEKS)})
