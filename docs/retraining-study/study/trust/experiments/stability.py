"""Experiment B: how often would the same candidate pass if the 21 comparison days had been slightly different?"""

import numpy as np

from study import resample
from study.approval import CONDITIONS
from study.labels import Labels, load_labels, v1_scores, version_scores
from study.metrics import AUTH, Outcome, blocked_normal, missed
from study.periods import FINAL, Window
from study.project import approve, approve_checks, policy_metrics
from study.trust.versions import VERSIONS


def resampled_ap(scores: np.ndarray, labels: Labels, window: Window, weights: np.ndarray) -> np.ndarray:
    """Average precision for many day-weight vectors, from one global ranking."""
    rows = np.flatnonzero(window.of(labels.day))
    order = np.argsort(-scores[rows], kind='stable')
    fraud, day = labels.fraud[rows][order], labels.day[rows][order] - window.first
    values = np.empty(len(weights))
    for i, weight in enumerate(weights):
        row_weight = weight[day].astype(float)
        found, seen = np.cumsum(row_weight * fraud), np.cumsum(row_weight)
        precision = np.divide(found, seen, out=np.zeros_like(found), where=seen > 0)
        values[i] = np.sum(precision * row_weight * fraud) / found[-1]
    return values


def resampled_outcome(scores: np.ndarray, labels: Labels, window: Window) -> Outcome:
    """The figures behind the five conditions, once per resample of the days."""
    weights, counts = resample.day_weights(window.length), labels.count(scores, window)
    fraud, blocked, block_caught = weights @ counts.fraud, weights @ counts.blocked, weights @ counts.block_caught
    return Outcome(ap=resampled_ap(scores, labels, window, weights), recall_71=(weights @ counts.auth_caught) / fraud,
                   recall_81=block_caught / fraud, precision_81=block_caught / blocked, blocked=blocked)


def stability(new: Outcome, old: Outcome) -> dict:
    """Share of the resamples in which each condition, and all of them together, are met."""
    changes = {condition.name: condition.change(new, old) for condition in CONDITIONS}
    passed = {condition.name: condition.accept(changes[condition.name]) for condition in CONDITIONS}
    return {'pass_all': float(np.mean(np.all(list(passed.values()), axis=0))),
            'conditions': {name: {'pass': float(passed[name].mean()), 'low': resample.low(changes[name]),
                                  'high': resample.high(changes[name])} for name in passed}}


def run() -> dict:
    labels, v1 = load_labels(), v1_scores()
    rows = FINAL.of(labels.day)
    fraud = labels.fraud[rows]
    reference = policy_metrics(fraud, v1[rows])
    print('v1', round(reference['pr_auc'], 4), int((v1[rows] >= AUTH).sum()), round(labels.count(v1, FINAL).recall, 4),
          flush=True)
    resampled_v1 = resampled_outcome(v1, labels, FINAL)
    results = {}
    for version in VERSIONS:
        scores = version_scores(version.scores)
        metrics = policy_metrics(fraud, scores[rows])
        results[version.key] = entry = {
            'ap': metrics['pr_auc'], 'missed_71': missed(fraud, scores[rows]),
            'blocked_normal': blocked_normal(fraud, scores[rows]),
            # Descriptive only: ranking quality at a fixed review budget, next to how many rows reach 71 points.
            'sent_71': int((scores[rows] >= AUTH).sum()), 'recall_top': labels.count(scores, FINAL).recall,
            'approved': approve(metrics, reference)[0], 'checks': approve_checks(metrics, reference),
            'stability': stability(resampled_outcome(scores, labels, FINAL), resampled_v1)}
        print(version.kind, version.rule, version.seed, round(entry['ap'], 4), entry['missed_71'],
              entry['blocked_normal'], entry['approved'], round(entry['stability']['pass_all'], 3), flush=True)
    return results
