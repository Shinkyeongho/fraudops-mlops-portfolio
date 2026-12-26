"""Experiment E: the same model scored on inputs whose customer keys were built with the other library's rule."""

from study.labels import load_labels, v1_scores, version_scores
from study.metrics import blocked_normal, missed
from study.periods import FINAL
from study.project import policy_metrics
from study.trust.pairs import failed_conditions
from study.trust.versions import VERSIONS


def run() -> dict:
    labels = load_labels()
    rows = FINAL.of(labels.day)
    fraud, v1 = labels.fraud[rows], v1_scores()[rows]
    results = {}
    for version in VERSIONS:
        entry = {}
        for name, saved in (('same', version.scores), ('other', version.scores_other_keys)):
            scores = version_scores(saved)[rows]
            failed = failed_conditions(fraud, scores, v1)
            entry[name] = {'ap': policy_metrics(fraud, scores)['pr_auc'], 'missed_71': missed(fraud, scores),
                           'blocked_normal': blocked_normal(fraud, scores), 'approved': not failed, 'failed': failed}
        results[version.key] = entry
        print(version.kind, 'trained', version.rule, 'served', version.other_rule, version.seed, entry['same'],
              entry['other'], flush=True)
    return results
