"""Second check of the eight weekly requests. It does not use the DAG's counting code.

The set of trainable transactions of every request is rebuilt from the two source tables. "New" is then the plain set
difference: transactions of this training set that the last completed run did not train on. The original DAG is checked
the same way, which shows how many of the labels it calls new were already trained on.
"""

import json

import pandas as pd
import pymysql

from study.folders import REPEAT

START = pd.Timestamp('2026-01-01')
problems = []


def day(n):
    return START + pd.Timedelta(days=n)


def read_tables():
    with pymysql.connect(unix_socket='/tmp/deep-mysql.sock', user='root', database='fraudops',
                         init_command="SET time_zone='+00:00'") as connection, connection.cursor() as cursor:
        cursor.execute('SELECT t.transaction_id, t.created_at, l.labeled_at, l.is_fraud FROM transactions t '
                       'JOIN fraud_labels l USING (transaction_id)')
        return pd.DataFrame(cursor.fetchall(), columns=['id', 'created', 'labeled', 'fraud']).set_index('id')


def training_set(rows, as_of, split_day):
    """Transactions from day 60 to the training end.

    Held back before `split_day`: 28 days of label delay, 21 evaluation and 16 selection days.
    """
    end = day(split_day - 28 - 21 - 16)
    return rows[(rows.created >= day(60)) & (rows.created < end) & (rows.labeled <= day(as_of))]


def stored(name):
    """What each request wrote to its own status file, by as-of day."""
    paths = (REPEAT / 'run' / name / 'service-requests').glob('*/status.json')
    found = [json.loads(path.read_text()) for path in paths]
    return dict(sorted((int(status['request_id'].split('day')[1]), status) for status in found))


def check_changed(rows, requests):
    """The windows move with the request, and only labels that no completed run has seen count as new."""
    print('changed copy')
    before = set()
    for as_of, status in requests.items():
        batch = training_set(rows, as_of, split_day=as_of)
        new = batch[~batch.index.isin(before)]
        trains = len(new) >= 10000 and batch.fraud.sum() >= 300
        want = {'new_confirmed': len(new), 'new_fraud': int(new.fraud.sum()), 'train_rows': len(batch),
                'train_fraud': int(batch.fraud.sum())}
        if status['counts'] != want or (status['state'] == 'completed') != trains:
            problems.append((as_of, status['state'], status['counts'], want))
        print(as_of, status['state'], want, 'already trained on', len(batch) - len(new))
        if trains:
            before = set(batch.index)


def check_original(rows, requests):
    """The windows stay where the first request put them."""
    print('original DAG')
    before = set()
    for as_of, status in requests.items():
        batch = training_set(rows, as_of, split_day=155)
        if status['counts']['new_confirmed'] != len(batch) or status['state'] != 'completed':
            problems.append((as_of, status['state'], status['counts'], len(batch)))
        print(as_of, status['state'], 'called new', status['counts']['new_confirmed'], 'already trained on',
              batch.index.isin(before).sum())
        before = set(batch.index)


if __name__ == '__main__':
    table, history, original = read_tables(), stored('repeat-history'), stored('repeat-original')
    check_changed(table, history)
    check_original(table, original)
    print('requests', len(history), len(original), 'differences', problems)
    raise SystemExit(bool(problems) or len(history) != 8 or len(original) != 8)
