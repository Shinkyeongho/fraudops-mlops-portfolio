"""Are the eight runs of the unchanged DAG the same work repeated? Compares inputs, scores and decisions run by run."""

import csv
import json

from study.repeat import RUN


def read_runs() -> list[tuple[dict, list[dict]]]:
    """Result and candidate scores of every run, in the order of their as-of day."""
    runs = []
    for path in (RUN / 'repeat-original/candidate-comparisons').glob('*/result.json'):
        with (path.parent / 'candidate_scores.csv').open() as file:
            runs.append((json.loads(path.read_text()), list(csv.DictReader(file))))
    return sorted(runs, key=lambda run: run[0]['as_of_day'])


def largest_gap(column: str, scores: list[dict], first: list[dict]):
    try:
        return max(abs(float(a[column]) - float(b[column])) for a, b in zip(scores, first))
    except ValueError:  # a text column: show one pair
        return scores[0][column], first[0][column]


if __name__ == '__main__':
    runs = read_runs()
    first, first_scores = runs[0]
    print('columns', list(first_scores[0]))
    for result, scores in runs:
        inputs = [key for key, digest in result['input_sha256'].items() if digest != first['input_sha256'][key]]
        gaps = {column: largest_gap(column, scores, first_scores) for column in first_scores[0]
                if [row[column] for row in scores] != [row[column] for row in first_scores]}
        print(result['as_of_day'], 'inputs that differ', inputs, 'score columns that differ', gaps, len(scores))
