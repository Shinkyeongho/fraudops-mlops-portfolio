"""Second check: recompute the published numbers from the raw CSV and the saved scores with separate code.

Nothing from analyze.py or the team DAG is used here. Differences are listed; the script fails if any is found.
Usage: verify.py [delay ...]
"""

import json
import sys

import numpy as np
import pandas as pd

from study.folders import OUT
from study.recheck import SHARE, Findings, raw_transactions, saved_scores

SEEDS = (42, 11, 101)
FIRST_DAY = [91 + 7 * k for k in range(13)]
findings = Findings()


def check_order(raw):
    """The row order behind the saved scores must be the raw order, or every number below is meaningless."""
    stored = np.load(OUT / 'labels.npz')
    findings.expect('rows', len(raw), len(stored['day']))
    findings.expect('transaction ids', (raw.TransactionID.to_numpy() != stored['transaction_id']).sum(), 0)
    findings.expect('days', (raw.day.to_numpy() != stored['day']).sum(), 0)
    findings.expect('labels', (raw.isFraud.to_numpy() != stored['fraud']).sum(), 0)


def population_stability(base, cur, inner):
    """Share per bin with half a count added, written with searchsorted instead of a histogram."""
    n = len(inner) + 1
    b = np.bincount(np.searchsorted(inner, base, side='right'), minlength=n) + .5
    c = np.bincount(np.searchsorted(inner, cur, side='right'), minlength=n) + .5
    b, c = b / b.sum(), c / c.sum()
    return float(((c - b) * (np.log(c) - np.log(b))).sum())


def deciles(x):
    return np.unique(np.quantile(x, np.arange(1, 10) / 10))


class Weeks:
    """One seed: column j holds the scores of model j."""

    def __init__(self, raw, ends, seed, drift):
        self.f, self.ends, self.drift = raw[['day', 'TransactionAmt', 'isFraud']].copy(), ends, drift
        for j, end in enumerate(ends):
            self.f.loc[self.f.day > end, j] = saved_scores(f'scores/candidate-{end}-{seed}')

    def recall71(self, j, last):
        x = self.f[(self.f.day > last - 7) & (self.f.day <= last) & (self.f.isFraud == 1)]
        return (x[j] >= .71).mean()

    def labels(self, j, k):
        f, ends = self.f, self.ends
        return (((f.day > ends[j]) & (f.day <= ends[k])).sum() >= 10_000
                and f[f.day <= ends[k]].isFraud.sum() >= 300)

    def psi(self, j, k):
        f = self.f
        before = f[(f.day > self.ends[j]) & (f.day < FIRST_DAY[j])]
        last = f[(f.day >= FIRST_DAY[k] - 7) & (f.day < FIRST_DAY[k])]
        return max(population_stability(before.TransactionAmt, last.TransactionAmt, deciles(before.TransactionAmt)),
                   population_stability(before[j], last[j], deciles(before[j])),
                   population_stability(before[j], last[j], np.array([.51, .71, .81]))) >= .1

    def feature_psi(self, j, k):
        values = self.drift[j][str(k)]
        return sum(v >= .1 for v in values) >= .5 * len(values)

    def recall(self, j, k):
        ends = self.ends
        return ends[k] >= ends[j] + 14 and self.recall71(j, ends[j] + 7) - self.recall71(j, ends[k]) >= .05

    def wants(self, policy, j, k):
        """Does the policy train again before week k?"""
        fixed = {'none': (), 'every_4': (4, 8, 12), 'every_2': (2, 4, 6, 8, 10, 12)}
        return k in fixed[policy] if policy in fixed else getattr(self, policy)(j, k)

    def follow(self, policy):
        """Weeks with a new model, and every simulated transaction with the score and alert it would have got."""
        serving, changed, parts = 0, [], []
        for k, start in enumerate(FIRST_DAY):
            if k and self.wants(policy, serving, k):
                serving = k
                changed.append(k)
            week = self.f[(self.f.day >= start) & (self.f.day < start + 7)][['day', 'isFraud']].copy()
            week['p'] = self.f[serving]
            week['alert'] = week.p.rank(method='first', ascending=False) <= round(SHARE * len(week))
            parts.append(week)
        return changed, pd.concat(parts)


def check_policy(name, entry, weeks, fraud_by_day):
    """Compare the three seeds and return the frauds found per day, averaged over them."""
    policy, caught = name.split('/')[1], []
    for seed, reported in zip(SEEDS, entry['seeds']):
        changed, x = weeks[seed].follow(policy)
        y = x.isFraud == 1
        findings.expect_equal(f'{name}/{seed}/weeks', changed, reported['retrain_weeks'])
        findings.expect(f'{name}/{seed}/recall', x.alert[y].mean(), reported['recall'], 1e-12)
        findings.expect(f'{name}/{seed}/recall_71', (x.p[y] >= .71).mean(), reported['recall_71'], 1e-12)
        findings.expect(f'{name}/{seed}/recall_81', (x.p[y] >= .81).mean(), reported['recall_81'], 1e-12)
        findings.expect(f'{name}/{seed}/blocked_normal', (x.p[~y] >= .81).sum(), reported['blocked_normal'])
        caught.append(x[x.alert & y].groupby('day').size().reindex(fraud_by_day.index, fill_value=0))
    daily = sum(caught) / 3
    findings.expect(f'{name}/mean recall', daily.sum() / fraud_by_day.sum(), entry['mean']['recall'], 1e-12)
    return daily


def check_intervals(delay, result, daily, fraud_by_day):
    """Bootstrap again with day weights and another random stream; only Monte Carlo error may remain."""
    weights = np.random.default_rng(7).multinomial(91, np.full(91, 1 / 91), size=10_000)
    total = weights @ fraud_by_day.to_numpy()
    for policy, entry in result['policies'].items():
        for other, key in (('none', 'versus_none'), ('labels', 'versus_weekly'), (result['best'], 'versus_best')):
            gap = weights @ (daily[policy] - daily[other]).to_numpy() / total
            low, high = np.quantile(gap, [.025, .975])
            findings.expect(f'{delay}/{policy}/{key} low', low, entry[key]['low'], .0015)
            findings.expect(f'{delay}/{policy}/{key} high', high, entry[key]['high'], .0015)


def check(raw, delay):
    result = json.loads((OUT / f'result-{delay}.json').read_text())
    ends = [day - 1 - delay for day in FIRST_DAY]
    findings.expect_equal(f'{delay}/cutoffs', ends, result['cutoffs'])
    drift = [json.loads((OUT / f'features-{end}.json').read_text())['psi'][str(delay)] for end in ends]
    weeks = {seed: Weeks(raw, ends, seed, drift) for seed in SEEDS}
    fraud_by_day = raw[(raw.isFraud == 1) & raw.day.between(91, 181)].groupby('day').size()
    daily = {policy: check_policy(f'{delay}/{policy}', entry, weeks, fraud_by_day)
             for policy, entry in result['policies'].items()}
    check_intervals(delay, result, daily, fraud_by_day)
    print(delay, 'checked', len(result['policies']), 'policies x 3 seeds')


if __name__ == '__main__':
    transactions = raw_transactions()
    check_order(transactions)
    for days in [int(a) for a in sys.argv[1:]] or (28, 14, 56):
        check(transactions, days)
    print('differences:', len(findings.problems))
    findings.close()
