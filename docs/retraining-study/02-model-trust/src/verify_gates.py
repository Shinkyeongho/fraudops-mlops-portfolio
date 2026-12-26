"""Second check of experiments B-F from the raw CSV and the saved scores, without the code behind gates.py.

Counts must match exactly. Bootstrap figures use another random stream and another method (rows are rebuilt for
every resample), so they are compared within sampling error.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from study.folders import OUT
from study.recheck import SHARE, Findings, raw_transactions, saved_scores

V1 = ('scores/v1-101-42', 101)
findings = Findings()
rng = np.random.default_rng(7)


def read(name):
    return json.loads((OUT / name).read_text())


def frame(raw, new, new_end, old, old_end, first, last):
    """Both models on the days first..last. A score file starts on the day after the training period of its model."""
    f = raw[(raw.day >= first) & (raw.day <= last)][['day', 'isFraud']].copy()
    for name, path, end in (('new', new, new_end), ('old', old, old_end)):
        offset = int((raw.day <= end).sum())
        # float32 scores would shift the average precision by 1e-9
        f[name] = saved_scores(path)[f.index.to_numpy() - offset].astype(float)
    return f


def figures(f, side):
    fraud, block, auth = f.isFraud == 1, f[side] >= .81, f[side] >= .71
    return dict(ap=average_precision_score(f.isFraud, f[side]), r81=(block & fraud).sum() / fraud.sum(),
                r71=(auth & fraud).sum() / fraud.sum(), p81=(block & fraud).sum() / max(block.sum(), 1),
                rate=block.mean(), missed=int((~auth & fraud).sum()), blocked=int((block & ~fraud).sum()))


def five_conditions(f):
    n, o = figures(f, 'new'), figures(f, 'old')
    ok = [n['ap'] - o['ap'] >= .005, n['r81'] >= o['r81'], n['r71'] >= o['r71'], o['p81'] - n['p81'] <= .02,
          abs(n['rate'] / o['rate'] - 1) <= .30]
    return ok, n


def top_recall(f, side):
    chosen = f.sort_values(side, ascending=False, kind='stable').head(round(SHARE * len(f)))
    return chosen.isFraud.sum() / f.isFraud.sum()


def candidate(end, seed):
    return f'scores/candidate-{end}-{seed}'


def model(fault, end, seed):
    return candidate(end, seed) if fault == 'healthy' else f'faults/{fault}-{end}-{seed}'


def check_counts(name, f, reported):
    ok, v = five_conditions(f)
    findings.expect(f'{name} ap', v['ap'], reported['ap'], 1e-9)
    findings.expect(f'{name} missed', v['missed'], reported['missed_71'])
    findings.expect(f'{name} blocked', v['blocked'], reported['blocked_normal'])
    findings.expect(f'{name} approved', all(ok), reported['approved'])


def check_stability(name, f, reported, resamples=150):
    """Draw whole days again and rebuild their rows."""
    groups = dict(list(f.groupby('day')))
    days = f.day.unique()
    passed = np.array([five_conditions(pd.concat([groups[day] for day in rng.choice(days, len(days))]))[0]
                       for _ in range(resamples)])
    want = np.array([reported['pass_all'], *(c['pass'] for c in reported['conditions'].values())])
    got = np.r_[passed.all(axis=1).mean(), passed.mean(axis=0)]
    for part, g, w in zip(('all', *reported['conditions']), got, want):
        findings.expect(f'{name} share passing {part}', g, w, 4 * np.sqrt(max(w * (1 - w), .005) / resamples))


def check_b(raw):
    for key, reported in read('gates-b.json').items():
        kind, rule, seed = key.split('/')
        f = frame(raw, f'versions/{kind}-{rule}-{seed}', 145, *V1, 162, 182)
        check_counts(f'B {key}', f, reported)
        if seed == '42':
            check_stability(f'B {key}', f, reported['stability'])


def check_e(raw):
    for key, reported in read('gates-e.json').items():
        kind, rule, seed = key.split('/')
        other = 'missing' if rule == 'text' else 'text'
        f = frame(raw, f'versions/{kind}-{rule}-served-{other}-{seed}', 145, *V1, 162, 182)
        check_counts(f'E {key}', f, reported['other'])


def lower_bound(gate, resamples=1000):
    """Recall difference on resampled days, 2.5% quantile."""
    n = round(SHARE * len(gate))
    hits = pd.DataFrame({side: (gate[side].rank(method='first', ascending=False) <= n) & (gate.isFraud == 1)
                         for side in ('new', 'old')}).assign(fraud=gate.isFraud)
    by_day = hits.groupby(gate.day).sum()
    draws = [by_day.loc[rng.choice(by_day.index, 21)].sum() for _ in range(resamples)]
    return np.quantile([(d.new - d.old) / d.fraud for d in draws], .025)


def check_pair(raw, name, reported, new, end, gap, with_bound):
    """The first three weeks decide, the next three show what the decision was worth."""
    old = candidate(end - gap, reported['seed'])
    gate = frame(raw, new, end, old, end - gap, end + 1, end + 21)
    later = frame(raw, new, end, old, end - gap, end + 22, end + 42)
    difference = top_recall(gate, 'new') - top_recall(gate, 'old')
    findings.expect(f'{name} team', all(five_conditions(gate)[0]), reported['team'])
    findings.expect(f'{name} difference', difference, reported['gate_difference'], 1e-12)
    findings.expect(f'{name} point', difference > 0, reported['point'])
    findings.expect(f'{name} later new', top_recall(later, 'new'), reported['future_new'], 1e-12)
    findings.expect(f'{name} later old', top_recall(later, 'old'), reported['future_old'], 1e-12)
    if with_bound:
        findings.expect(f'{name} low', lower_bound(gate), reported['low'], .004)


def check_c_and_d(raw):
    for i, r in enumerate(read('gates-c.json')['pairs']):
        check_pair(raw, f"C {r['new']}/{r['gap']}/{r['seed']}", r, candidate(r['new'], r['seed']), r['new'], r['gap'],
                   with_bound=i % 10 == 0)
    for i, r in enumerate(read('faults.json')):
        check_pair(raw, f"D {r['fault']}/{r['cutoff']}/{r['seed']}", r, model(r['fault'], r['cutoff'], r['seed']),
                   r['cutoff'], 28, with_bound=i % 6 == 0)


def cut_for(f, point):
    """Lowest score of the new model that still belongs to its first N rows, N = rows the old model sends."""
    return f.new.nlargest(int((f.old >= point).sum())).min()


def own_cuts(f, low, high):
    """Move the new model's scores so that its cut-offs fall on 71 and 81 points, then reuse the fixed-point check."""
    moved = f.assign(new=np.select([f.new >= high, f.new >= low], [.9, .75], .1))
    ok, v = five_conditions(moved)
    # The move leaves the ranking untouched, so average precision comes from the original scores.
    ok[0] = average_precision_score(f.isFraud, f.new) - average_precision_score(f.isFraud, f.old) >= .005
    return all(ok), v


def check_f(raw):
    result = read('gates-f.json')
    for key, r in result['versions'].items():
        path = 'versions/' + key.replace('/', '-')
        choose, judge = (frame(raw, path, 145, *V1, *days) for days in ((146, 161), (162, 182)))
        low, high = cut_for(choose, .71), cut_for(choose, .81)
        findings.expect(f'F {key} cut 71', low, r['cuts'][0], 1e-12)
        findings.expect(f'F {key} cut 81', high, r['cuts'][1], 1e-12)
        same = r['same_window']
        for name, cuts, want in (('', (low, high), r),
                                 (' same window', (cut_for(judge, .71), cut_for(judge, .81)), same)):
            approved, v = own_cuts(judge, *cuts)
            findings.expect(f'F {key}{name} approved', approved, all(want['checks']))
            findings.expect(f'F {key}{name} missed', v['missed'], want['missed'])
            findings.expect(f'F {key}{name} blocked', v['blocked'], want['blocked_normal'])
    for r in result['pairs'] + result['faults']:
        end, fault, gap = r.get('new', r.get('cutoff')), r.get('fault', 'healthy'), r.get('gap', 28)
        f = frame(raw, model(fault, end, r['seed']), end, candidate(end - gap, r['seed']), end - gap, end + 1, end + 21)
        findings.expect(f"F pair {fault}/{end}/{gap}/{r['seed']}",
                        own_cuts(f, cut_for(f, .71), cut_for(f, .81))[0], r['aligned'])


if __name__ == '__main__':
    transactions = raw_transactions()
    if (transactions.TransactionID.to_numpy() != np.load(OUT / 'labels.npz')['transaction_id']).any():
        raise SystemExit('The saved scores are in another row order than the raw file')
    for check in (check_b, check_e, check_c_and_d, check_f):
        check(transactions)
    print('checked', findings.checked, 'differences', len(findings.problems))
    findings.close()
