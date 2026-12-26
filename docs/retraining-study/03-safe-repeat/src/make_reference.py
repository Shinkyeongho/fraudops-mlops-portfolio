"""A small stand-in for the serving model, so the DAG can score its reference. Not a quality claim."""

import json
import pickle

import mlflow
import pandas as pd

from study.folders import use_code
from study.repeat import CHANGED_COPY, RUN
from study.repeat.database import connect
from study.training import class_weight

use_code(CHANGED_COPY)
from preprocessing.features import FeatureBuilder  # noqa: E402
from preprocessing.silver import clean  # noqa: E402
from serving.predictor import FraudPredictor, to_frame  # noqa: E402
from training.candidates import make_candidate  # noqa: E402

TRAIN_BEFORE = '2026-03-17'
WHOLE_NUMBERS = ('TransactionID', 'TransactionDT', 'day', 'hour', 'dow', 'has_identity')
META = {'model_name': 'fraud-model', 'model_version': '1', 'algorithm': 'lightgbm'}
FOLDER, MODEL = RUN / 'reference/1', RUN / 'reference-model'


def read_labeled() -> pd.DataFrame:
    with connect() as connection:
        return pd.read_sql('SELECT t.transaction_id, t.model_features, l.is_fraud FROM transactions t '
                           'JOIN fraud_labels l USING (transaction_id) WHERE t.created_at < %s ORDER BY t.created_at',
                           connection, params=(TRAIN_BEFORE,))


def column_type(name: str, column: pd.Series) -> str:
    """Counts that are whole numbers here may be missing for a later transaction, so only time columns stay integer."""
    if not pd.api.types.is_numeric_dtype(column):
        return 'object'
    whole = not column.isna().any() and column.dtype.kind != 'f'
    return 'int64' if whole and name in WHOLE_NUMBERS else 'float64'


def input_schema(records: list[dict]) -> dict[str, str]:
    probe = clean(pd.DataFrame.from_records(records).assign(TransactionID=0, has_identity=0))
    return {name: column_type(name, probe[name]) for name in probe}


def save_bundle(builder, schema: dict[str, str], samples: list[dict]) -> None:
    """The files that the serving code of the team expects next to a model."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    (RUN / 'input_schema.json').write_text(json.dumps(schema))
    for name, content in (('input_schema', schema), ('meta', META), ('samples', samples)):
        (FOLDER / f'{name}.json').write_text(json.dumps(content))
    with (FOLDER / 'feature_builder.pkl').open('wb') as file:
        pickle.dump(builder, file)


if __name__ == '__main__':
    rows = read_labeled()
    records = [json.loads(value) for value in rows.model_features]
    schema = input_schema(records)
    silver, y = to_frame(records, schema), rows.is_fraud.to_numpy()
    builder = FeatureBuilder().fit(silver)
    model = make_candidate('lightgbm', class_weight(y)).set_params(n_estimators=150, n_jobs=2)
    model.fit(builder.transform(silver), y)
    picks = [dict(record) for record in records[:5]]
    scores = FraudPredictor(model, builder, schema, META).score(picks)
    save_bundle(builder, schema, [{'input': record, 'expected_score': float(score)}
                                  for record, score in zip(records, scores)])
    if not MODEL.exists():
        mlflow.lightgbm.save_model(model, str(MODEL))
    stored = FraudPredictor.load('1', artifacts_root=str(FOLDER.parent), model_uri=str(MODEL))
    print('reference trained on', len(rows), 'rows,', len(builder.feature_names), 'features,', stored.self_check())
