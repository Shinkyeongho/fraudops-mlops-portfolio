"""The exchangeable parts on small made-up data: policies, approval conditions, customer keys and the data check."""

import numpy as np
import pandas as pd
import pytest

from study import approval
from study.labels import Labels
from study.metrics import measure
from study.periods import SIMULATED, WEEKS, all_cutoffs, cutoff, week
from study.project import approve, features, policy_metrics
from study.timing.policies import POLICIES, average_caught_by_day, schedule
from study.timing.replay import Replay
from study.trust.data_check import Profile, reasons_to_stop
from study.trust.versions import VERSIONS, customer_keys

PER_DAY = 100


@pytest.fixture(scope='module')
def replay() -> Replay:
    """Every model finds the frauds up to four weeks after its training and none later."""
    day = np.repeat(np.arange(1, 183), PER_DAY)
    fraud = np.tile(np.arange(PER_DAY) == 0, 182)
    cut = [cutoff(k, 28) for k in range(WEEKS)]
    scores = [np.where(day <= end, np.nan, np.where(fraud & (day <= end + 28 + 28), .9, .1)) for end in cut]
    return Replay(Labels(day, fraud, np.ones(len(day))), 28, cut, scores)


def test_calendar():
    assert (SIMULATED.first, SIMULATED.last, SIMULATED.length) == (91, 181, 91)
    assert week(WEEKS - 1).last == SIMULATED.last
    assert cutoff(0, 28) == 62 and min(all_cutoffs()) == 34 and max(all_cutoffs()) == 160


def test_schedules_of_the_simple_policies(replay):
    assert schedule(replay, POLICIES['none']) == [0] * WEEKS
    assert schedule(replay, POLICIES['every_4']) == [0] * 4 + [4] * 4 + [8] * 4 + [12]


def test_another_policy_can_be_passed_in(replay):
    assert schedule(replay, lambda replay, j, k: k == 5) == [0] * 5 + [5] * 8


def test_training_every_four_weeks_finds_more_than_never_training(replay):
    never, every_4 = (average_caught_by_day([replay], POLICIES[name]) for name in ('none', 'every_4'))
    assert every_4.sum() == SIMULATED.length and never.sum() < every_4.sum()


@pytest.mark.parametrize('seed', range(20))
def test_condition_table_gives_the_answer_of_the_project_code(seed):
    rng = np.random.default_rng(seed)
    fraud = rng.random(4000) < .05
    old = np.clip(rng.normal(.35 + .35 * fraud, .2), 0, 1)
    new = np.clip(old + rng.normal(.02 * fraud, .05), 0, 1)
    expected = approve(policy_metrics(fraud, new), policy_metrics(fraud, old))[0]
    assert approval.approved(measure(fraud, new), measure(fraud, old)) == expected


def test_key_rule_is_active_only_inside_the_block():
    rows = pd.DataFrame({'card1': [1000, 1001], 'addr1': [315.0, np.nan], 'day': [10, 10], 'D1': [3.0, 3.0]})
    original = features.add_uid
    with customer_keys('text'):
        assert features.add_uid(rows).notna().all()
    with pytest.raises(RuntimeError), customer_keys('text'):
        raise RuntimeError
    assert features.add_uid is original


def test_twelve_versions_with_their_file_names():
    assert len(VERSIONS) == 12 and len({version.key for version in VERSIONS}) == 12
    assert VERSIONS[0].scores_other_keys == 'xgboost-text-served-missing-42'


def test_data_check_names_every_reason():
    usual = Profile(1000, .03, .03, np.array([1.0, .5, 0.0]))
    assert reasons_to_stop(usual, usual) == []
    broken = Profile(700, .01, .03, np.array([1.0, .1, 0.0]))
    assert reasons_to_stop(broken, usual) == ['rows', 'recent_fraud_rate', 'empty_columns:1']
