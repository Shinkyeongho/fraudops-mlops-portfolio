"""Follow-up to A (added after seeing seed 42): can the recorded Airflow run be reproduced exactly?

Run with the Airflow environment (pandas 2.3.3, LightGBM 4.6.0, XGBoost 3.4.1).
Usage: airflow_versions.py <text|pandas2> <lightgbm|xgboost>
  text     only the customer-key rule of pandas 2.3
  pandas2  the whole feature step under real pandas 2.3.3 (pandas2_gold.py)
"""

import sys
import time

from study.trust.versions import FOLDER, save, score_after_145, train_until_145

if __name__ == '__main__':
    inputs, kind = sys.argv[1:]
    name = f'airflow-{inputs}-{kind}-42'
    if not (FOLDER / f'{name}.npy').exists():
        started = time.time()
        save(name, score_after_145(train_until_145(inputs, kind), inputs))
        print(inputs, kind, round(time.time() - started), 's', flush=True)
