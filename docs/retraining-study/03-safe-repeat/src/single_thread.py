"""Topic 1 trained with one thread. Are repeated one-thread trainings identical without any other setting?"""

from study.repeat.one_training import train_once

if __name__ == '__main__':
    print('RESULT one thread', *train_once(n_jobs=1), flush=True)
