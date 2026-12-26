"""How many labels each way of counting calls "new" on the eight weekly requests, using the DAG's own assess_rows().

Nothing is trained here; a request that reaches the thresholds is treated as completed.
"""

from collections.abc import Callable
import json
import os

from study.folders import use_code
from study.repeat import CHANGED_COPY, RUN
from study.repeat.requests import DAYS, LABEL_DELAY, environment, iso, selected_transaction

os.environ.update(environment('history', 'count-rules'))
use_code(CHANGED_COPY)
from config import RETRAIN_MIN_NEW_FRAUD, RETRAIN_MIN_NEW_LABELS  # noqa: E402
from fraudops_retraining_history import rolling_windows  # noqa: E402
from fraudops_retraining_service import assess_rows, query_service_rows, settings_from_env  # noqa: E402

BASE = settings_from_env()


def fixed(day: int, last: dict | None) -> dict:
    """The original DAG: windows and start of new labels never move."""
    return dict(BASE)


def start_only(day: int, last: dict | None) -> dict:
    """Both move after a completed run, but the definition of "new" does not change."""
    moved = BASE | rolling_windows(iso(day), BASE, LABEL_DELAY)
    return moved | {'new_after': last['as_of']} if last else moved


def changed(day: int, last: dict | None) -> dict:
    """The changed copy: labels that enter the training split for the first time also count."""
    moved = start_only(day, last)
    return moved | {'previous_train_end': last['train_end']} if last else moved


RULES: dict[str, Callable[[int, dict | None], dict]] = {
    'fixed': fixed, 'start_only': start_only, 'changed': changed}


def count(rule: str) -> list[dict]:
    """Counts of the eight requests. `last` is what the last completed request would have stored."""
    selected, results, last, loaded = selected_transaction(), [], None, None
    for day in DAYS:
        settings = RULES[rule](day, last)
        if settings != loaded:  # the rows depend on the settings alone
            rows, loaded = query_service_rows(settings, [selected]), settings
        request = {'request_id': f'{rule}-{day}', 'selected_transaction_ids': [selected], 'reason': 'count',
                   'as_of_time': iso(day)}
        counts = assess_rows(rows, request, settings)[1]
        trains = (counts['new_confirmed'] >= RETRAIN_MIN_NEW_LABELS
                  and counts['train_fraud'] >= RETRAIN_MIN_NEW_FRAUD)
        results.append({'day': day, **counts, 'trains': trains})
        print(rule, results[-1], flush=True)
        if trains:
            last = {'as_of': iso(day), 'train_end': settings['train_end']}
    return results


if __name__ == '__main__':
    (RUN / 'count-rules.json').write_text(json.dumps({rule: count(rule) for rule in RULES}, indent=1))
