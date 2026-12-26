"""Second check of the input-drift share: rebuild it from the stored inputs with pandas.cut instead of prepare.py."""

import json

import numpy as np
import pandas as pd

from study.folders import OUT

CASES = ((62, 28, 6), (62, 28, 12), (34, 56, 6), (104, 14, 9))  # last training day, label delay, week


def psi_by_pandas(before, now):
    """PSI of one input; missing values are one extra bin."""
    b, c = pd.Series(before), pd.Series(now)
    inner = np.unique(b.dropna().quantile(np.arange(1, 10) / 10)) if b.notna().any() else np.array([])
    edges = np.r_[-np.inf, inner, np.inf]

    def share(s):
        counts = np.r_[pd.cut(s, edges, right=False).value_counts(sort=False).to_numpy(), s.isna().sum()] + .5
        return counts / counts.sum()

    pb, pc = share(b), share(c)
    return ((pc - pb) * np.log(pc / pb)).sum()


def check(day, cut, delay, week):
    """Print both shares of drifted inputs and return the largest PSI gap."""
    info = json.loads((OUT / f'features-{cut}.json').read_text())
    first = (cut - (90 - delay)) // 7
    X = np.load(OUT / 'gold' / f'{cut}.npy', mmap_mode='r')
    base = X[(day > cut) & (day < 91 + 7 * first)]
    now = X[(day >= 84 + 7 * week) & (day < 91 + 7 * week)]
    mine = np.array([psi_by_pandas(base[:, j], now[:, j]) for j in range(X.shape[1])])
    stored = np.array(info['psi'][str(delay)][str(week)])
    gap = np.abs(mine - stored).max()
    print(cut, delay, week, 'share', round(float((mine >= .1).mean()), 4), 'stored',
          round(float((stored >= .1).mean()), 4), 'largest PSI gap', float(gap))
    return gap


if __name__ == '__main__':
    days = np.load(OUT / 'labels.npz')['day']
    raise SystemExit(bool(max(check(days, *case) for case in CASES) > 1e-6))
