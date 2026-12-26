"""Why do repeated runs of the unchanged DAG give slightly different models from the same training file?

LightGBM times two ways of building histograms at the start of every training and keeps the faster one, unless one is
forced. The sums are added in a different order, so the trees can differ. This trains on the training file of the first
run several times and says which way was used. Run with the Airflow environment.
Usage: repeat_training.py <auto|col|row> <times>
"""

import json
import subprocess
import sys
import time

from study.repeat.one_training import HISTOGRAM_WAYS


def train_in_own_process(way: str) -> tuple[list[str], list[str], str]:
    """The way LightGBM chose, the result line, and the whole output in case there is no result."""
    settings = json.dumps({'verbosity': 1, **HISTOGRAM_WAYS[way]})
    done = subprocess.run([sys.executable, '-m', 'study.repeat.one_training', settings], capture_output=True, text=True)
    lines = (done.stdout + done.stderr).splitlines()
    chosen = [line.split('Auto-choosing ')[1].split(' multi')[0] for line in lines if 'Auto-choosing' in line]
    return chosen, [line for line in lines if line.startswith('RESULT')], '\n'.join(lines)


if __name__ == '__main__':
    way, times = sys.argv[1], int(sys.argv[2])
    for i in range(times):
        started = time.time()
        chosen, result, output = train_in_own_process(way)
        print(way, i, chosen or 'forced', result or output[-1500:], round(time.time() - started, 1), 's', flush=True)
