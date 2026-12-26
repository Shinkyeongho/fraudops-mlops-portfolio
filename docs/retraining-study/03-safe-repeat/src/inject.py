"""Five failures injected into the changed DAG copy.

Each step is a real `airflow dags test` run; afterwards the history table and the files are read directly. The steps
build on each other and run in the order of FAILURES. Needs an empty retraining_history table.
"""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import pymysql

from study.repeat import RUN
from study.repeat.database import SOCKET, connect
from study.repeat.requests import command, environment, log_file, prepare_airflow

NAME = 'inject'
OUTPUT = RUN / NAME


class Report:
    """What was observed after each failure. The file is rewritten after every step."""

    def __init__(self, path: Path):
        self.path, self.steps = path, {}

    def add(self, step: str, **facts) -> None:
        self.steps.setdefault(step, {}).update(facts)
        self.path.write_text(json.dumps(self.steps, indent=1, ensure_ascii=False, default=str))
        print(step, json.dumps(self.steps[step], ensure_ascii=False, default=str)[:900], flush=True)

    def names(self, passed: bool) -> list[str]:
        return [step for step, facts in self.steps.items() if bool(facts.get('passed')) == passed]


def history(request_id: str | None = None) -> list[dict]:
    """Rows of the history table, oldest first."""
    where, values = (' WHERE request_id=%s', (request_id,)) if request_id else ('', ())
    with connect(autocommit=True) as connection, connection.cursor(pymysql.cursors.DictCursor) as cursor:
        cursor.execute('SELECT request_id, run_id, run_status, attempts, previous_run_id, reason, settings, '
                       'started_at, finished_at, comparison_key FROM retraining_history' + where
                       + ' ORDER BY retraining_id', values)
        return [{key: str(value) if value is not None and key.endswith('_at') else value
                 for key, value in row.items()} for row in cursor.fetchall()]


def request_folder(request_id: str) -> Path:
    return OUTPUT / 'service-requests' / hashlib.sha256(request_id.encode()).hexdigest()[:24]


def status(request_id: str) -> dict:
    """What the request wrote about itself. Empty while the file is missing or half written."""
    try:
        return json.loads((request_folder(request_id) / 'status.json').read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def models() -> dict[str, int]:
    """Every stored training result with its modification time: a second training would change this."""
    return {str(path.relative_to(OUTPUT)): path.stat().st_mtime_ns
            for path in sorted((OUTPUT / 'candidate-comparisons').rglob('result.json'))}


@dataclass(frozen=True)
class Run:
    """One DAG run in its own process group, so that it can be killed with all its tasks."""
    request_id: str
    process: subprocess.Popen
    log: Path

    @classmethod
    def start(cls, request_id: str, day: int, home: str = NAME) -> 'Run':
        env = environment('history', NAME, home)
        prepare_airflow(env)
        log = log_file(NAME, f'{request_id}-{home}-{int(time.time())}')
        with log.open('w') as output:
            process = subprocess.Popen(command(request_id, day), env=env, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        return cls(request_id, process, log)

    def wait_until(self, check: Callable[[], bool], limit: float = 400) -> None:
        """Poll until check() is true. Fails loudly if the run ends first."""
        end = time.time() + limit
        while time.time() < end:
            if check():
                return
            if self.process.poll() is not None:
                raise RuntimeError(f'run ended early with {self.process.returncode}: {self.log}')
            time.sleep(.2)
        raise TimeoutError(self.log)

    def wait_for_training(self) -> None:
        """The reference scores are the last file before the model is trained."""
        scores = request_folder(self.request_id) / 'snapshot/reference_scores.csv'
        self.wait_until(lambda: status(self.request_id).get('phase') == 'execute' and scores.exists())

    def kill(self) -> None:
        os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()

    def finish(self) -> int:
        return self.process.wait()


def stop_database() -> None:
    subprocess.run(['mariadb-admin', f'--socket={SOCKET}', 'shutdown'], check=True)


def start_database() -> None:
    subprocess.run(['sh', str(Path(__file__).with_name('start_db.sh'))], check=True)
    for _ in range(60):
        try:
            return connect().close()
        except pymysql.err.OperationalError:
            time.sleep(.5)


def killed_while_training(report: Report) -> None:
    """The worker is killed while the model is training; the same request is sent again."""
    run = Run.start('f1', 155)
    run.wait_for_training()
    time.sleep(3)
    run.kill()
    before = history('f1')[0]
    code, final = Run.start('f1', 155).finish(), history('f1')
    same_settings = final[0]['settings'] == before['settings']
    report.add('1_killed_while_training', status_after_kill=before['run_status'], exit_after_resend=code,
               rows=len(final), run_status=final[0]['run_status'], attempts=final[0]['attempts'],
               same_settings=same_settings,
               passed=len(final) == 1 and final[0]['run_status'] == 'completed' and same_settings)


def killed_before_history(report: Report) -> None:
    """The worker is killed after the result file is written and before the history row is closed.

    A lock on the row holds the DAG exactly between the two writes. The next request has to repair the row; the
    following step looks at that and completes this entry.
    """
    run = Run.start('f2', 169)
    run.wait_for_training()
    with connect(autocommit=False) as locker, locker.cursor() as cursor:
        cursor.execute('SELECT run_status FROM retraining_history WHERE request_id=%s FOR UPDATE', ('f2',))
        run.wait_until(lambda: status('f2').get('state') == 'completed')
        time.sleep(1)
        run.kill()
        locker.rollback()
    report.add('2_killed_before_history', status_file=status('f2').get('state'),
               history_after_kill=history('f2')[0]['run_status'])


def database_down(report: Report) -> None:
    """The database stops while the next request is training. Its first task must also repair the row of request 2."""
    run = Run.start('f3', 183)
    run.wait_for_training()
    repaired = history('f2')[0]
    stop_database()
    code_down, trained_before = run.finish(), models()
    start_database()
    waiting = history('f3')[0]
    killed = report.steps['2_killed_before_history']['history_after_kill']
    report.add('2_killed_before_history', repaired_status=repaired['run_status'],
               next_starts_from=waiting['previous_run_id'], run_id=repaired['run_id'],
               passed=killed == 'running' and repaired['run_status'] == 'completed'
               and waiting['previous_run_id'] == repaired['run_id'])
    code, final = Run.start('f3', 183).finish(), history('f3')
    same_settings = final[0]['settings'] == waiting['settings']
    report.add('3_database_down', exit_while_down=code_down, history_after_restart=waiting['run_status'],
               status_file_then=status('f3').get('state'), exit_after_resend=code, rows=len(final),
               run_status=final[0]['run_status'], attempts=final[0]['attempts'], same_settings=same_settings,
               trained_again=models() != trained_before,
               passed=code_down != 0 and len(final) == 1 and final[0]['run_status'] == 'completed' and same_settings)


def finished_request_again(report: Report) -> None:
    rows, results = history(), models()
    code = Run.start('f3', 183).finish()
    same_rows, same_results = history() == rows, models() == results
    report.add('4_finished_request_again', exit=code, history_unchanged=same_rows, results_unchanged=same_results,
               passed=code == 0 and same_rows and same_results)


def same_request_twice(report: Report) -> None:
    """The same request is sent twice at the same time, from two separate Airflow homes."""
    before = set(models())
    runs = [Run.start('f5', 197), Run.start('f5', 197, home='inject-second')]
    codes, final = [run.finish() for run in runs], history('f5')
    new_results = len(set(models()) - before)
    report.add('5_same_request_twice', exits=codes, rows=len(final), run_status=final[0]['run_status'],
               new_results=new_results,
               passed=len(final) == 1 and final[0]['run_status'] == 'completed' and new_results == 1)


FAILURES = (killed_while_training, killed_before_history, database_down, finished_request_again, same_request_twice)

if __name__ == '__main__':
    if history():
        raise SystemExit('retraining_history must be empty')
    findings = Report(RUN / 'inject-report.json')
    for failure in FAILURES:
        failure(findings)
    print('passed', findings.names(passed=True), 'failed', findings.names(passed=False))
