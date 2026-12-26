"""Second check of the repeated trainings, written without the code that produced them.

Labels come from the raw transaction file, scores from the saved arrays. Recall for the same number of reviews, the 95%
lower bound (other random days, other method) and the five approval conditions are calculated again.
"""

import json

import numpy as np
import pandas as pd

from study.folders import OUT
from study.recheck import raw_transactions, saved_scores


def frame(raw, path, after):
    later = raw[raw.day > after]
    f = pd.DataFrame({'day': later.day.to_numpy(), 'fraud': later.isFraud.to_numpy(),
                      'score': saved_scores(path).astype(float)})
    return f[f.day.between(162, 182)].reset_index(drop=True)


def average_precision(f):
    g = f.sort_values('score', ascending=False).groupby('score', sort=False).fraud.agg(['sum', 'size']).cumsum()
    recall = g['sum'] / f.fraud.sum()
    return float((recall.diff().fillna(recall.iloc[0]) * g['sum'] / g['size']).sum())


def facts(f):
    sent, blocked, frauds = f[f.score >= .71], f[f.score >= .81], f.fraud.sum()
    found = f.nlargest(1132, 'score', keep='first').groupby('day').fraud.sum().reindex(range(162, 183), fill_value=0)
    return dict(ap=average_precision(f), missed=int(frauds - sent.fraud.sum()), normal=int((blocked.fraud == 0).sum()),
                r71=sent.fraud.sum() / frauds, r81=blocked.fraud.sum() / frauds, p81=blocked.fraud.mean(),
                rate=len(blocked) / len(f), found=found)


def team_approves(n, old):
    return (n['ap'] - old['ap'] >= .005 and n['r81'] >= old['r81'] and n['r71'] >= old['r71']
            and n['p81'] >= old['p81'] - .02 and .7 <= n['rate'] / old['rate'] <= 1.3)


def lower_bound(gain, total, rng):
    """In percentage points, from 3,000 resamples of the 21 days."""
    picks = [rng.choice(21, 21) for _ in range(3000)]
    return np.quantile([100 * gain[pick].sum() / total[pick].sum() for pick in picks], .025)


if __name__ == '__main__':
    transactions, stored = raw_transactions(), np.load(OUT / 'labels.npz')
    print('labels equal to the raw file:', len(transactions) == len(stored['fraud'])
          and bool((transactions.isFraud.to_numpy() == stored['fraud']).all())
          and bool((transactions.day.to_numpy() == stored['day']).all()))
    v1 = frame(transactions, 'scores/v1-101-42', 101)
    old, total = facts(v1), v1.groupby('day').fraud.sum().to_numpy()
    random, worst = np.random.default_rng(7), 0
    for name, before in json.loads((OUT / 'repeat-same-count.json').read_text()).items():
        new = facts(frame(transactions, f'versions/{name}', 145))
        gain = (new['found'] - old['found']).to_numpy()
        gap, low = 100 * gain.sum() / total.sum(), lower_bound(gain, total, random)
        worst = max(worst, abs(low - before['low']))
        same = (new['missed'] == before['missed_71'] and abs(gap - before['gap']) < .006
                and (low > -1) == before['passes'])
        print(f"{name:34s} missed {new['missed']} normal {new['normal']} "
              f"team {'pass' if team_approves(new, old) else 'fail'} | gap {gap:.2f} low {low:.2f} | equal {same}")
    print('v1 missed', old['missed'], 'normal', old['normal'], '| largest difference of the lower bound',
          round(worst, 3))
