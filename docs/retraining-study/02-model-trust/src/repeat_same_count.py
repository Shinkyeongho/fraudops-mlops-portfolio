"""Does the recommended comparison give the same answer for repeated trainings?

The comparison: same number of reviews, 95% lower bound above -1 point. Recall for the 1,132 highest scores of days
162-182 against v1. Days are drawn again 10,000 times, both models on the same days.
"""

import json

from study import resample
from study.folders import OUT
from study.labels import load_labels, v1_scores, version_scores
from study.metrics import missed
from study.periods import FINAL
from study.trust.versions import FOLDER

FIRST_RUNS = ('lightgbm-text-42', 'airflow-text-lightgbm-42', 'airflow-pandas2-lightgbm-42', 'lightgbm-missing-42',
              'xgboost-text-42', 'xgboost-missing-42', 'airflow-pandas2-xgboost-42')
LIMIT = -1                      # percentage points


def compare(name: str) -> dict:
    labels, scores = load_labels(), version_scores(name)
    new, old, rows = labels.count(scores, FINAL), labels.count(v1_scores(), FINAL), FINAL.of(labels.day)
    # The cut-off is set once on the whole window, as in the report; only the days are drawn again.
    gain, draws = new.caught - old.caught, resample.day_draws(FINAL.length)
    gaps = 100 * gain[draws].sum(axis=1) / new.fraud[draws].sum(axis=1)
    lower = round(resample.low(gaps), 2)
    return {'missed_71': missed(labels.fraud[rows], scores[rows]), 'recall_top': round(100 * new.recall, 2),
            'gap': round(100 * gain.sum() / new.fraud.sum(), 2), 'low': lower, 'passes': lower > LIMIT}


if __name__ == '__main__':
    repeats = sorted(path.stem for pattern in ('again-*.npy', 'way-*.npy') for path in FOLDER.glob(pattern))
    result = {}
    for name in [*repeats, *FIRST_RUNS]:
        result[name] = compare(name)
        print(name, result[name])
    (OUT / 'repeat-same-count.json').write_text(json.dumps(result, indent=1))
