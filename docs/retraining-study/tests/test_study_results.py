"""The published result files hold enough to repeat the last steps of the calculation without data."""

import json
from pathlib import Path

import pytest

import analyze
import explore
from study.trust.experiments import rules
from study.trust.pairs import Comparison, decide

STUDY = Path(__file__).resolve().parents[1]


def published(name: str):
    return json.loads((STUDY / name).read_text())


@pytest.mark.parametrize('delay', [14, 28, 56])
def test_recommended_policy_follows_from_the_policy_table(delay):
    result = published(f'01-retraining-timing/results/result-{delay}.json')
    close, recommended = analyze.cheapest(result['policies'])
    assert (close, recommended) == (result['not_distinguishable_from_best'], result['recommended'])


@pytest.mark.parametrize('delay', [14, 28, 56])
def test_signal_table_follows_from_the_model_pairs(delay):
    pairs = published(f'01-retraining-timing/results/result-{delay}.json')['pairs']
    stored = published(f'01-retraining-timing/results/explore-{delay}.json')
    assert explore.signal_table(pairs) == {'pairs': stored['pairs'], 'signals': stored['signals']}


def test_rule_summary_follows_from_the_pairs():
    stored = published('02-model-trust/results/gates-c.json')
    assert json.loads(json.dumps(rules.summary_table(stored['pairs']))) == stored['summary']


@pytest.mark.parametrize('name', ['gates-c', 'faults'])
def test_decisions_follow_from_the_stored_differences(name):
    stored = published(f'02-model-trust/results/{name}.json')
    for row in stored['pairs'] if name == 'gates-c' else stored:
        result = Comparison(row['gate_difference'], row['low'], 0, [] if row['team'] else ['failed'], 0, 0)
        assert decide(result) == {rule: row[rule] for rule in ('always', 'team', 'point', 'not_worse', 'better')}
