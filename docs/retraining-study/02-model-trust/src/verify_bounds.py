"""Second check, part 2: every 95% lower bound behind the approval decisions (C and D), and the data check rebuilt from
the raw labels and columns. Shares no code with gates.py or faults.py. Uses its own random draws."""

from functools import cache
import json

import numpy as np
import pandas as pd

from study.folders import OUT
from study.recheck import SHARE, saved_scores

LIMITS = (('not_worse', -.01), ('better', 0))

labels = np.load(OUT / 'labels.npz')
day, fraud = labels['day'].astype(int), labels['fraud'].astype(int)
rng = np.random.default_rng(20261223)
read_scores = cache(saved_scores)


def daily_hits(name, end, days):
    """Fraud caught per day inside the highest 1.93% of the window, and all fraud per day."""
    d, y = day[day > end], fraud[day > end]
    inside = (d >= days[0]) & (d <= days[-1])
    s, d, y = pd.Series(read_scores(name)[inside]), d[inside], y[inside]
    top = (s.rank(method='first', ascending=False) <= round(SHARE * len(s))).to_numpy()
    return np.array([(top & (y == 1) & (d == k)).sum() for k in days]), np.array([y[d == k].sum() for k in days])


def bound(new, end, old, old_end):
    days = np.arange(end + 1, end + 22)
    a, total = daily_hits(new, end, days)
    b, _ = daily_hits(old, old_end, days)
    pick = rng.integers(0, 21, (10000, 21))
    return np.quantile((a - b)[pick].sum(1) / total[pick].sum(1), .025)


def candidate(end, seed):
    return f'scores/candidate-{end}-{seed}'


def jobs(pairs, faults):
    """Reported row, score file and last training day of the new model, and how much older the old model is."""
    for r in pairs:
        yield r, candidate(r['new'], r['seed']), r['new'], r['gap']
    for r in faults:
        broken = f"faults/{r['fault']}-{r['cutoff']}-{r['seed']}"
        yield r, candidate(r['cutoff'], r['seed']) if r['fault'] == 'healthy' else broken, r['cutoff'], 28


def check_bounds(pairs, faults):
    gaps, flips = [], []
    for r, new, end, gap in jobs(pairs, faults):
        low = bound(new, end, candidate(end - gap, r['seed']), end - gap)
        gaps.append(abs(low - r['low']))
        flips += [(name, new, gap, round(low, 5), round(r['low'], 5)) for name, limit in LIMITS
                  if (low > limit) != r[name]]
    print('lower bounds', len(gaps), 'largest difference', round(max(gaps), 5), 'changed decisions', len(flips), flips)


def rebuilt_reasons(fault, end):
    """The third reason (emptied columns) needs the 470 built features and is not rebuilt here."""
    rows, y = day <= end, fraud.copy()
    if fault == 'unconfirmed_labels':
        y[day > end - 28] = 0
    if fault == 'partial_load':
        rows &= day > end - 14
    early, reasons = rows & (day <= end - 28), []
    if rows.sum() < .8 * (day <= end - 28).sum():
        reasons.append('rows')
    if early.any() and y[rows & (day > end - 28)].mean() < .5 * y[early].mean():
        reasons.append('recent_fraud_rate')
    return reasons


def check_reasons(faults):
    wrong = sum([reason for reason in r['data_reasons'] if not reason.startswith('empty_columns')]
                != rebuilt_reasons(r['fault'], r['cutoff']) for r in faults)
    print('row-count and fraud-rate reasons', len(faults), 'different', wrong)


if __name__ == '__main__':
    fault_rows = json.loads((OUT / 'faults.json').read_text())
    check_bounds(json.loads((OUT / 'gates-c.json').read_text())['pairs'], fault_rows)
    check_reasons(fault_rows)
