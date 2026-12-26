"""Follow-up to A: the whole team preprocessing under real pandas 2.3.3, compared with the 'text' inputs value by value.

Run with the Airflow environment. Writes versions/pandas2.npy.
"""

import numpy as np
import pandas as pd

from study.folders import OUT
from study.periods import TRAIN_END
from study.project import features
from study.training import CHUNK
from study.trust.versions import FOLDER, load_matrix


def build(silver: pd.DataFrame, builder) -> np.ndarray:
    """Written to disk part by part: this environment holds the cleaned table in more memory."""
    X = np.lib.format.open_memmap(FOLDER / 'pandas2.npy', mode='w+', dtype=np.float32,
                                  shape=(len(silver), len(builder.feature_names)))
    for start in range(0, len(silver), CHUNK):
        X[start:start + CHUNK] = builder.transform(silver.iloc[start:start + CHUNK]).to_numpy(dtype=np.float32)
    X.flush()
    return X


def show_difference(name: str, a: np.ndarray, b: np.ndarray) -> None:
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if same.all():
        return
    both = ~same & ~np.isnan(a) & ~np.isnan(b)
    print(name, 'rows', int((~same).sum()), 'missing pattern', int((np.isnan(a) != np.isnan(b)).sum()),
          'largest gap', float(np.abs(a[both] - b[both]).max()) if both.any() else 0)


if __name__ == '__main__':
    # The cleaned table of the team code; only the feature step depends on the key rule.
    table = pd.read_parquet(OUT / 'silver.parquet')
    ids = np.load(OUT / 'labels.npz')['transaction_id']
    print('pandas', pd.__version__, 'numpy', np.__version__, 'same row order',
          bool((table.TransactionID.to_numpy() == ids).all()), flush=True)
    fitted = features.FeatureBuilder().fit(table[table.day <= TRAIN_END])
    built, text = build(table, fitted), load_matrix('text')
    for j, column in enumerate(fitted.feature_names):
        show_difference(column, np.array(built[:, j]), np.array(text[:, j]))
