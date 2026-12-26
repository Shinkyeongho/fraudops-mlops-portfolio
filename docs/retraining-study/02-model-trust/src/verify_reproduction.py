"""Counts of the runs with the inputs of the real Airflow environment, computed from the raw CSV without gates.py."""

import json

import numpy as np
from sklearn.metrics import average_precision_score

from study.folders import OUT
from study.recheck import raw_transactions, saved_scores

RUNS = ('text-lightgbm', 'pandas2-lightgbm', 'pandas2-xgboost')


def look(raw, name, end):
    window = raw.day.between(162, 182).to_numpy()
    fraud = raw.isFraud.to_numpy()[window] == 1
    s = saved_scores(name)[window[(raw.day > end).to_numpy()]].astype(float)
    block, auth = s >= .81, s >= .71
    top = np.argsort(-s, kind='stable')[:1132]
    return {'ap': float(average_precision_score(fraud, s)), 'missed_71': int((fraud & ~auth).sum()),
            'blocked_normal': int((block & ~fraud).sum()), 'sent_71': int(auth.sum()),
            'recall_top': float(fraud[top].sum() / fraud.sum()), 'r81': float((block & fraud).sum() / fraud.sum()),
            'r71': float((auth & fraud).sum() / fraud.sum()), 'p81': float((block & fraud).sum() / block.sum()),
            'rate': float(block.mean())}


def conditions(new, old):
    return [new['ap'] - old['ap'] >= .005, new['r81'] >= old['r81'], new['r71'] >= old['r71'],
            old['p81'] - new['p81'] <= .02, abs(new['rate'] / old['rate'] - 1) <= .3]


if __name__ == '__main__':
    transactions = raw_transactions()
    v1, result = look(transactions, 'scores/v1-101-42', 101), {}
    for name in RUNS:
        n = look(transactions, f'versions/airflow-{name}-42', 145)
        checks = conditions(n, v1)
        result[name] = {**n, 'checks': checks, 'approved': all(checks)}
        print(name, n['missed_71'], n['blocked_normal'], n['sent_71'], round(100 * n['recall_top'], 1),
              round(100 * (n['r81'] - v1['r81']), 2), all(checks))
    (OUT / 'reproduction.json').write_text(json.dumps(result, indent=1))
