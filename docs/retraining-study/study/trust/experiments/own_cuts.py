"""Experiment F: does the verdict still flip when the new model may use its own cut-offs?

The cut-offs are set so that the new model sends as many transactions to 71+ and 81+ as the old one. Reads the results
of experiments C and D, so gates.py c and faults.py judge have to run first.
"""

import json

import numpy as np

from study.approval import check
from study.folders import OUT
from study.labels import candidate_scores, load_labels, v1_scores, version_scores
from study.metrics import AUTH, BLOCK, blocked_normal, measure, missed
from study.periods import FINAL, SELECTION
from study.trust.faults import GAP, HEALTHY, fault_scores
from study.trust.pairs import gate_window
from study.trust.versions import VERSIONS


def equal_count_cuts(new: np.ndarray, old: np.ndarray) -> list[float]:
    """Cut-offs at which the new model sends as many transactions as the old one from 71 and 81. Uses no labels."""
    ranked = np.sort(new)[::-1]
    counts = [int((old >= point).sum()) for point in (AUTH, BLOCK)]
    return [float(ranked[count - 1]) if count else np.inf for count in counts]


def conditions_met(fraud: np.ndarray, new: np.ndarray, old: np.ndarray, cuts=(AUTH, BLOCK)) -> list[bool]:
    """The five conditions with the new model read at its own cut-offs."""
    return list(check(measure(fraud, new, *cuts), measure(fraud, old)).values())


def version_verdicts() -> dict:
    """The twelve models of experiment A against v1."""
    labels, v1 = load_labels(), v1_scores()
    choose, judge = SELECTION.of(labels.day), FINAL.of(labels.day)
    fraud, old = labels.fraud[judge], v1[judge]
    results = {}
    for version in VERSIONS:
        scores = version_scores(version.scores)
        new, cuts = scores[judge], equal_count_cuts(scores[choose], v1[choose])
        # Added after seeing that the cuts of days 146-161 reject all twelve: equal counts inside the judged window.
        same_window = equal_count_cuts(new, old)
        results[version.key] = entry = {
            'cuts': cuts, 'checks': conditions_met(fraud, new, old, cuts),
            'fixed_checks': conditions_met(fraud, new, old), 'missed': missed(fraud, new, cuts[0]),
            'sent': int((new >= cuts[0]).sum()), 'blocked_normal': blocked_normal(fraud, new, cuts[1]),
            'same_window': {'checks': conditions_met(fraud, new, old, same_window),
                            'missed': missed(fraud, new, same_window[0]),
                            'blocked_normal': blocked_normal(fraud, new, same_window[1])}}
        print(version.kind, version.rule, version.seed, 'fixed', all(entry['fixed_checks']), 'aligned',
              all(entry['checks']), entry['cuts'], entry['missed'], entry['blocked_normal'], flush=True)
    return results


def pair_verdict(new: np.ndarray, end: int, gap: int, seed: int) -> dict:
    """A model trained up to `end` against the one that is `gap` days older."""
    labels = load_labels()
    rows = gate_window(end).of(labels.day)
    a, b = new[rows], candidate_scores(end - gap, seed)[rows]
    checks = conditions_met(labels.fraud[rows], a, b, equal_count_cuts(a, b))
    return {'checks': checks, 'aligned': all(checks)}


def read_result(name: str):
    return json.loads((OUT / name).read_text())


def take(row: dict, *names: str) -> dict:
    return {name: row[name] for name in names}


def run() -> dict:
    versions = version_verdicts()
    pairs = [take(row, 'new', 'gap', 'seed', 'team', 'future_new', 'future_old')
             | pair_verdict(fault_scores(HEALTHY, row['new'], row['seed']), row['new'], row['gap'], row['seed'])
             for row in read_result('gates-c.json')['pairs']]
    faults = [take(row, 'fault', 'cutoff', 'seed', 'team', 'future_new', 'future_old')
              | pair_verdict(fault_scores(row['fault'], row['cutoff'], row['seed']), row['cutoff'], GAP, row['seed'])
              for row in read_result('faults.json')]
    blocked = [row for row in pairs if not row['team']]
    print('pairs: aligned rejects', sum(not row['aligned'] for row in pairs), 'of', len(pairs), '| team rejected',
          len(blocked), 'of which aligned accepts', sum(row['aligned'] for row in blocked))
    for fault in dict.fromkeys(row['fault'] for row in faults):
        part = [row for row in faults if row['fault'] == fault]
        print(fault, 'team stops', sum(not row['team'] for row in part), 'aligned stops',
              sum(not row['aligned'] for row in part), 'of', len(part))
    return {'versions': versions, 'pairs': pairs, 'faults': faults}
