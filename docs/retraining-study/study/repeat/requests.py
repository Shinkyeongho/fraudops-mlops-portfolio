"""Retraining requests that run through the real DAG with `airflow dags test`."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from study.repeat import CHANGED_COPY, ORIGINAL_COPY, RUN, database

ORIGIN = pd.Timestamp('2026-01-01', tz='UTC')   # day 0 of the data set
DAYS = range(155, 205, 7)       # eight weekly requests
LABEL_DELAY = 28
SELECTED = RUN / 'selected.json'                # the transaction that every request names
CODES = {'history': CHANGED_COPY, 'original': ORIGINAL_COPY}


def iso(day: int) -> str:
    return (ORIGIN + pd.to_timedelta(day, unit='D')).isoformat()


def fixed_split() -> dict[str, str]:
    """The original DAG never moves its split, so it keeps the one of the first request."""
    end = DAYS[0] - LABEL_DELAY
    return {'FRAUDOPS_TRAIN_START': iso(60), 'FRAUDOPS_TRAIN_END': iso(end - 37),
            'FRAUDOPS_CALIBRATION_END': iso(end - 21), 'FRAUDOPS_EVALUATION_END': iso(end),
            'FRAUDOPS_NEW_LABELS_AFTER': iso(60), 'FRAUDOPS_LABEL_DELAY_DAYS': str(LABEL_DELAY)}


def database_accounts() -> dict[str, str]:
    """setup.sh creates both accounts; the password is only for this local database."""
    return {'FRAUDOPS_DB_HOST': database.HOST, 'FRAUDOPS_DB_PORT': str(database.PORT), 'FRAUDOPS_DB_USER': 'reader',
            'FRAUDOPS_DB_PASSWORD': 'local-only', 'FRAUDOPS_HISTORY_DB_USER': 'history',
            'FRAUDOPS_HISTORY_DB_PASSWORD': 'local-only'}


def environment(code: str, name: str, home: str | None = None) -> dict[str, str]:
    """Everything the DAG reads. `code` picks the copy, `name` the output folder, `home` another Airflow home."""
    return {**os.environ, 'AIRFLOW_HOME': str(RUN / f'airflow-{home or name}'),
            'AIRFLOW__CORE__DAGS_FOLDER': str(CODES[code] / 'airflow/dags'),
            'AIRFLOW__CORE__LOAD_EXAMPLES': 'False', 'PYTHONWARNINGS': 'ignore', 'PYTHONDONTWRITEBYTECODE': '1',
            'PATH': str(Path(sys.executable).parent) + ':' + os.environ['PATH'], 'OMP_NUM_THREADS': '2',
            **database_accounts(), **fixed_split(), 'FRAUDOPS_RETRAIN_OUTPUT': str(RUN / name),
            'FRAUDOPS_ML_SOURCE': str(CHANGED_COPY / 'ml'), 'FRAUDOPS_INPUT_SCHEMA': str(RUN / 'input_schema.json'),
            'FRAUDOPS_REFERENCE_VERSION': '1', 'FRAUDOPS_REFERENCE_MODEL_URI': str(RUN / 'reference-model'),
            'FRAUDOPS_MODEL_ARTIFACTS': str(RUN / 'reference'), 'FRAUDOPS_LABEL_SOURCES': '["ieee-cis-replay"]',
            'FRAUDOPS_RETRAIN_HISTORY': 'on' if code == 'history' else 'off'}


def selected_transaction() -> int:
    return json.loads(SELECTED.read_text())


def command(request_id: str, day: int) -> list[str]:
    request = {'request_id': request_id, 'selected_transaction_ids': [selected_transaction()],
               'reason': 'repeated-run test', 'as_of_time': iso(day)}
    return ['airflow', 'dags', 'test', 'fraudops_retraining', '--conf',
            json.dumps({'candidate_model': 'lightgbm', 'service_request': request})]


def prepare_airflow(env: dict[str, str]) -> None:
    home = Path(env['AIRFLOW_HOME'])
    home.mkdir(parents=True, exist_ok=True)
    if not (home / 'airflow.db').exists():
        subprocess.run(['airflow', 'db', 'migrate'], env=env, check=True, capture_output=True)


def log_file(name: str, title: str) -> Path:
    folder = RUN / name / 'logs'
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{title}.txt'
