"""Fill the throwaway database with real IEEE-CIS transactions, one third of them, days 60-182.

created_at follows the original transaction time; a label arrives 28 days later. Only the columns the model
inputs need most are stored, because this test is about run control, not model quality.
"""

import json

import pandas as pd

from study.folders import RAW
from study.repeat.database import USE_UTC, connect
from study.repeat.requests import LABEL_DELAY, ORIGIN, SELECTED

COLUMNS = ['TransactionID', 'TransactionDT', 'TransactionAmt', 'ProductCD', 'P_emaildomain', 'dist1', 'isFraud',
           *[f'card{i}' for i in range(1, 7)], 'addr1', 'addr2', *[f'C{i}' for i in range(1, 15)],
           'D1', 'D2', 'D4', 'D10', 'D15', *[f'M{i}' for i in range(1, 10)]]
FIRST_DAY, LAST_DAY, ONE_IN = 60, 182, 3
BATCH = 5000
INSERT_TRANSACTION = ('INSERT INTO transactions (transaction_id, idempotency_key, source_dataset, '
                      'source_transaction_id, amount, model_features, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s)')
INSERT_LABEL = 'INSERT INTO fraud_labels VALUES (%s,%s,%s,%s)'


def read_transactions() -> pd.DataFrame:
    raw = pd.read_csv(RAW / 'train_transaction.csv', usecols=COLUMNS)
    day = raw.TransactionDT // 86400
    return raw[day.between(FIRST_DAY, LAST_DAY) & (raw.TransactionID % ONE_IN == 0)].reset_index(drop=True)


def model_features(raw: pd.DataFrame) -> list[str]:
    """One JSON text per transaction, without its missing values."""
    records = raw.drop(columns=['TransactionID', 'isFraud']).astype(object).to_dict('records')
    return [json.dumps({name: value for name, value in row.items() if value == value and value is not None},
                       default=float) for row in records]


def sql_time(times: pd.Series) -> list[str]:
    return times.dt.strftime('%Y-%m-%d %H:%M:%S').tolist()


def rows_to_insert(raw: pd.DataFrame) -> tuple[list[tuple], list[tuple]]:
    created = ORIGIN + pd.to_timedelta(raw.TransactionDT, unit='s')
    labeled = sql_time(created + pd.Timedelta(days=LABEL_DELAY))
    ids = raw.TransactionID.tolist()
    transactions = [(key, f'ieee-{key}', 'train', key, amount, features, time) for key, amount, features, time
                    in zip(ids, raw.TransactionAmt.tolist(), model_features(raw), sql_time(created))]
    return transactions, [(key, label, 'ieee-cis-replay', time) for key, label, time
                          in zip(ids, raw.isFraud.tolist(), labeled)]


def insert(transactions: list[tuple], labels: list[tuple]) -> None:
    with connect(init_command=USE_UTC) as connection, connection.cursor() as cursor:
        cursor.execute('SELECT COUNT(*) FROM transactions')
        if cursor.fetchone()[0]:
            raise SystemExit('transactions already loaded')
        for start in range(0, len(transactions), BATCH):
            cursor.executemany(INSERT_TRANSACTION, transactions[start:start + BATCH])
            cursor.executemany(INSERT_LABEL, labels[start:start + BATCH])
        connection.commit()


if __name__ == '__main__':
    table = read_transactions()
    insert(*rows_to_insert(table))
    SELECTED.write_text(json.dumps(int(table.TransactionID[0])))
    print('rows', len(table), 'fraud', int(table.isFraud.sum()), 'per day',
          round(len(table) / (LAST_DAY - FIRST_DAY + 1)))
