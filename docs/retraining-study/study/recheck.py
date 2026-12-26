"""Shared by the verify_*.py scripts only: the raw transactions and a list of the differences found.

Nothing here or in those scripts comes from the code that produced the results. The numbers 71, 81 and 1132 / 58731 are
therefore written again on purpose.
"""

import numpy as np
import pandas as pd

from study.folders import OUT, RAW

SHARE = 1132 / 58731


def raw_transactions() -> pd.DataFrame:
    """The Kaggle file in time order, which is also the row order of every saved score file."""
    raw = pd.read_csv(RAW / 'train_transaction.csv',
                      usecols=['TransactionID', 'TransactionDT', 'TransactionAmt', 'isFraud'])
    raw = raw.sort_values(['TransactionDT', 'TransactionID'], kind='stable').reset_index(drop=True)
    raw['day'] = raw.TransactionDT // 86400
    return raw


def saved_scores(name: str) -> np.ndarray:
    return np.load(OUT / f'{name}.npy')


class Findings:
    """Collects every value that is not the one in the result file."""

    def __init__(self):
        self.checked = 0
        self.problems = []

    def expect(self, name, got, want, tolerance=0.0):
        self.checked += 1
        if abs(float(got) - float(want)) > tolerance:
            self.problems.append((name, float(got), float(want)))

    def expect_equal(self, name, got, want):
        self.checked += 1
        if got != want:
            self.problems.append((name, got, want))

    def close(self):
        """Print the differences and end the script. It fails if there is one."""
        for problem in self.problems[:40]:
            print(problem)
        raise SystemExit(bool(self.problems))
