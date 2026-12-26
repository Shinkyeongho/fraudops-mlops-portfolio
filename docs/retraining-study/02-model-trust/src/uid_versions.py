"""Does the pandas version alone explain the different inputs of the two experiments?

Build the inputs with both key rules in one environment and compare the missing-value counts with the audit that the
Airflow run stored. study/trust/versions.py explains the two rules.
"""

import json

import numpy as np
import pandas as pd

from study.folders import PROJECT
from study.labels import load_silver
from study.periods import TRAIN_END
from study.project import features
from study.trust.versions import customer_keys

AUDIT = PROJECT / 'docs/evaluation/kyeongho-final-evidence/two-candidate/result.json'
CHUNK = 120_000


def missing_counts(silver: pd.DataFrame) -> dict[str, int]:
    builder = features.FeatureBuilder().fit(silver)
    parts = (builder.transform(silver.iloc[start:start + CHUNK]).isna().sum() for start in range(0, len(silver), CHUNK))
    return sum(parts).astype(int).to_dict()


if __name__ == '__main__':
    print('pandas', pd.__version__, pd.Series([315.0, np.nan]).astype(str).tolist())
    table = load_silver()
    table = table[table.day <= TRAIN_END]
    stored = json.loads(AUDIT.read_text())['audit']['train']['feature_null_counts']
    for name, rule in (('installed pandas', 'missing'), ('pandas 2 text rule', 'text')):
        with customer_keys(rule):
            nulls = missing_counts(table)
        wrong = [column for column, count in nulls.items() if count != stored.get(column, 0)]
        print(f'{name}: columns whose missing count differs from the Airflow audit = {len(wrong)}', wrong[:3],
              flush=True)
