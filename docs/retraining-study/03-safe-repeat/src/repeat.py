"""Eight weekly requests, first through the changed copy, then through the unchanged DAG.

Usage: repeat.py [history|original ...]
"""

import sys
import time

from request import run
from study.repeat.requests import DAYS

if __name__ == '__main__':
    for code in sys.argv[1:] or ('history', 'original'):
        for day in DAYS:
            started, name, request_id = time.time(), f'repeat-{code}', f'{code}-day{day}'
            print(name, request_id, day, 'exit', run(code, name, request_id, day, {}), flush=True)
            print(code, day, round(time.time() - started), 's', flush=True)
