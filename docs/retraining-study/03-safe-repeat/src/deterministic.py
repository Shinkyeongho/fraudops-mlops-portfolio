"""Does LightGBM's documented setting for stable results make repeated trainings identical?

Same file as repeat_training.py. Usage: deterministic.py <threads>
"""

import sys

from study.repeat.one_training import train_once

if __name__ == '__main__':
    threads = int(sys.argv[1])
    print('RESULT deterministic threads', threads,
          *train_once(deterministic=True, force_row_wise=True, n_jobs=threads), flush=True)
