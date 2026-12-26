"""Topic 3: is it safe to run the retraining again and again?

These modules use the code copies that setup.sh makes under REPEAT, not study.project:

    REPEAT/repo      copy of the project code with the changes of this topic (03-safe-repeat/src/dags)
    REPEAT/original  unchanged copy of the retraining DAG
    REPEAT/run       results and logs of every run
"""

from study.folders import REPEAT

CHANGED_COPY, ORIGINAL_COPY, RUN = REPEAT / 'repo', REPEAT / 'original', REPEAT / 'run'
