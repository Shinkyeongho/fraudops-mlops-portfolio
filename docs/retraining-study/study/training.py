"""Training inputs and models. Features and model settings are those of the project code."""

import json

import numpy as np

from study.folders import OUT

CHUNK = 60_000                  # rows transformed at a time, to keep the memory use low


def transform(builder, table) -> np.ndarray:
    """All rows of the cleaned table as model inputs."""
    return np.concatenate([builder.transform(table.iloc[start:start + CHUNK]).to_numpy(dtype=np.float32)
                           for start in range(0, len(table), CHUNK)])


def save_inputs(cutoff: int, X: np.ndarray, info: dict) -> None:
    (OUT / 'gold').mkdir(parents=True, exist_ok=True)
    np.save(OUT / 'gold' / f'{cutoff}.npy', X)
    info_path(cutoff).write_text(json.dumps(info))  # written last: its presence means that the matrix is complete


def load_inputs(cutoff: int) -> np.ndarray:
    """Inputs of all transactions, built with the statistics of days 1..cutoff."""
    return np.load(OUT / 'gold' / f'{cutoff}.npy', mmap_mode='r')


def info_path(cutoff: int):
    return OUT / f'features-{cutoff}.json'


def input_info(cutoff: int) -> dict:
    """Input names, their weekly PSI and the share of known customers per day."""
    return json.loads(info_path(cutoff).read_text())


def class_weight(y: np.ndarray) -> float:
    return float((y == 0).sum() / (y == 1).sum())


def train(kind: str, X, y: np.ndarray, seed: int, **settings):
    """Fit the LightGBM or XGBoost candidate of the team. `settings` replace single parameters."""
    from study.project import make_candidate

    model = make_candidate(kind, class_weight(y), seed)
    if settings:
        model.set_params(**settings)
    return model.fit(X, y)


def fraud_score(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
