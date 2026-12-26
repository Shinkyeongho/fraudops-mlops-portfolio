"""Run one retraining request through the real DAG.

Usage: request.py <original|history> <output name> <request id> <as-of day> [KEY=VALUE ...]
"""

import subprocess
import sys

from study.repeat.requests import command, environment, log_file, prepare_airflow


def run(code: str, name: str, request_id: str, day: int, extra: dict[str, str]) -> int:
    """Exit code of the DAG run. Its output goes to the log folder of `name`."""
    env = environment(code, name) | extra
    prepare_airflow(env)
    with log_file(name, request_id).open('a') as log:
        return subprocess.run(command(request_id, day), env=env, stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == '__main__':
    code, name, request_id, day, *pairs = sys.argv[1:]
    print(name, request_id, day, 'exit',
          run(code, name, request_id, int(day), dict(pair.split('=', 1) for pair in pairs)))
