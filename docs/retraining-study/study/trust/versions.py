"""Experiment A and its follow-ups: the same data and settings, only the customer key of incomplete rows differs.

add_uid() joins card1, addr1 and an account start day as text. pandas 2 turns a missing value into the text 'nan', so
such rows still get a key; pandas 3 keeps it missing, so they get none.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from study.folders import OUT
from study.labels import load_labels
from study.periods import SEEDS, TRAIN_END
from study.project import features
from study.training import fraud_score, train

FOLDER = OUT / 'versions'
KINDS = ('xgboost', 'lightgbm')


def key_pandas2(df):
    def text(column):
        return column.astype(str).fillna('nan').astype(object)

    return text(df['card1']) + '_' + text(df['addr1']) + '_' + text((df['day'] - df['D1']).round())


# 'text' is what pandas 2.3 does. 'missing' is the installed pandas, so it means pandas 3.1 in the analysis environment.
KEY_RULES = {'text': key_pandas2, 'missing': features.add_uid}


@contextmanager
def customer_keys(rule: str):
    """Let the team preprocessing build its customer keys with one of the rules."""
    original = features.add_uid
    features.add_uid = KEY_RULES[rule]
    try:
        yield
    finally:
        features.add_uid = original


@dataclass(frozen=True)
class Version:
    """One of the twelve models: kind of model, key rule of its inputs and seed."""
    kind: str
    rule: str
    seed: int

    @property
    def other_rule(self) -> str:
        return next(rule for rule in KEY_RULES if rule != self.rule)

    @property
    def key(self) -> str:
        return f'{self.kind}/{self.rule}/{self.seed}'

    @property
    def scores(self) -> str:
        return f'{self.kind}-{self.rule}-{self.seed}'

    @property
    def scores_other_keys(self) -> str:
        """The same model, but the serving side builds customer keys with the other rule."""
        return f'{self.kind}-{self.rule}-served-{self.other_rule}-{self.seed}'


VERSIONS = tuple(Version(kind, rule, seed) for kind in KINDS for rule in KEY_RULES for seed in SEEDS)


def load_matrix(inputs: str) -> np.ndarray:
    return np.load(FOLDER / f'{inputs}.npy', mmap_mode='r')


def train_until_145(inputs: str, kind: str, seed: int = 42, **settings):
    labels = load_labels()
    n = labels.rows_until(TRAIN_END)
    return train(kind, load_matrix(inputs)[:n], labels.fraud[:n].astype(int), seed, **settings)


def score_after_145(model, inputs: str) -> np.ndarray:
    return fraud_score(model, load_matrix(inputs)[load_labels().rows_until(TRAIN_END):])


def save(name: str, values: np.ndarray) -> None:
    np.save(FOLDER / f'{name}.npy', values)
