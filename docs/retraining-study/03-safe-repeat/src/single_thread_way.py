"""Same check as single_thread.py with the histogram method forced. Usage: single_thread_way.py [col|row]"""

import sys

from study.repeat.one_training import HISTOGRAM_WAYS, train_once

if __name__ == '__main__':
    way = sys.argv[1] if len(sys.argv) > 1 else 'auto'
    print('RESULT one thread', sys.argv[1:], *train_once(n_jobs=1, **HISTOGRAM_WAYS[way]), flush=True)
