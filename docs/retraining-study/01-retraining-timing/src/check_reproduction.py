"""Compare the two reproduction models with the numbers the team published (tolerance written before running)."""

import numpy as np

from study.folders import OUT
from study.labels import load_labels
from study.metrics import average_precision, blocked_normal, missed
from study.periods import FINAL, Window

METRICS = {'ap': average_precision, 'missed': missed}
EXPECTED = (('v1', 101, Window(102, 130), 'ap', .6663), ('v1', 101, FINAL, 'ap', .5287),
            ('candidate', 145, FINAL, 'ap', .6069), ('candidate', 145, FINAL, 'missed', 1209))

if __name__ == '__main__':
    labels = load_labels()
    for kind, end, window, metric, expected in EXPECTED:
        path = OUT / 'scores' / f'{kind}-{end}-42.npy'
        if not path.exists():
            print(kind, end, 'not finished')
            continue
        part = window.of(labels.day)
        fraud, scores = labels.fraud[part], labels.align(np.load(path), end)[part]
        value = METRICS[metric](fraud, scores)
        print(kind, (window.first, window.last), metric, round(value, 4), 'team', expected, 'difference',
              round(value - expected, 4), 'blocked normal', blocked_normal(fraud, scores),
              'missed<71', missed(fraud, scores))
