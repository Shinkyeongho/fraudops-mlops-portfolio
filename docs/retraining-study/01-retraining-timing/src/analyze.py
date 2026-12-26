"""Stage 3: replay every policy week by week, compare them and write result-<delay>.json.

Usage: analyze.py [delay ...]
"""

import itertools
import json
import sys

import numpy as np

from study import resample
from study.folders import OUT
from study.labels import Labels, load_labels
from study.periods import DELAYS, SEEDS, SIMULATED, WEEKS, week, week_start
from study.timing.policies import POLICIES, average_caught_by_day, schedule
from study.timing.replay import Replay
from study.training import input_info


def summarize(replay: Replay, use: list[int]) -> dict:
    """Totals over the 13 weeks when `use` says which model serves each week."""
    cells = [replay.cells[j, k] for k, j in enumerate(use)]
    fraud = replay.labels.fraud_by_day(SIMULATED).sum()
    retrain_weeks = [k for k in range(1, WEEKS) if use[k] != use[k - 1]]

    def total(name):
        return sum(getattr(cell.counts, name).sum() for cell in cells)

    return {'retrain_weeks': retrain_weeks, 'retrainings': len(retrain_weeks), 'caught': int(total('caught')),
            'recall': float(total('caught') / fraud), 'recall_71': float(total('auth_caught') / fraud),
            'recall_81': float(total('block_caught') / fraud), 'blocked_normal': int(total('blocked_normal')),
            'caught_amount': float(sum(cell.caught_amount for cell in cells)),
            'mean_weekly_ap': float(np.mean([cell.ap for cell in cells]))}


def policy_results(replays: list[Replay]) -> dict:
    results = {}
    for name, policy in POLICIES.items():
        seeds = [summarize(replay, schedule(replay, policy)) for replay in replays]
        mean = {key: float(np.mean([seed[key] for seed in seeds])) for key in seeds[0] if key != 'retrain_weeks'}
        results[name] = {'mean': mean, 'seeds': seeds}
    return results


def add_intervals(results: dict, caught: dict[str, np.ndarray], fraud: np.ndarray) -> str:
    """Paired bootstrap over the 91 days, on the seed average. Returns the policy with the highest recall."""
    draws = resample.day_draws(len(fraud))
    found = fraud[draws].sum(axis=1)
    recall = {name: caught[name][draws].sum(axis=1) / found for name in results}
    best = max(results, key=lambda name: results[name]['mean']['recall'])

    def difference(a, b):
        gap = recall[a] - recall[b]
        return {'difference': float((caught[a].sum() - caught[b].sum()) / fraud.sum()),
                'low': resample.low(gap), 'high': resample.high(gap)}

    for name, entry in results.items():
        entry['recall_interval'] = [resample.low(recall[name]), resample.high(recall[name])]
        entry['versus_none'] = difference(name, 'none')
        entry['versus_weekly'] = difference(name, 'labels')
        entry['versus_best'] = difference(name, best)
    return best


def all_schedules(replays: list[Replay], fraud: int) -> dict:
    """Every possible choice of retraining weeks (2^12), grouped by the number of retrainings."""
    caught = np.mean([[[replay.cells[j, k].counts.caught.sum() if j <= k else 0 for k in range(WEEKS)]
                       for j in range(WEEKS)] for replay in replays], axis=0)
    by_count = {}
    for choice in itertools.product((0, 1), repeat=WEEKS - 1):
        use, value = 0, caught[0][0]
        for k, retrain in enumerate(choice, 1):
            use = k if retrain else use
            value += caught[use][k]
        weeks = [k for k, retrain in enumerate(choice, 1) if retrain]
        by_count.setdefault(len(weeks), []).append((value / fraud, weeks))
    return {count: {'best': max(found)[0], 'best_weeks': max(found)[1],
                    'median': float(np.median([recall for recall, _ in found])), 'worst': min(found)[0],
                    'schedules': len(found)} for count, found in sorted(by_count.items())}


def average_recall(replays: list[Replay], j: int, k: int) -> float:
    """Model j in week k, averaged over the seeds."""
    fraud = replays[0].labels.fraud_by_day(week(k)).sum()
    return float(np.mean([replay.cells[j, k].counts.caught.sum() for replay in replays]) / fraud)


def signals(replays: list[Replay], j: int, k: int) -> dict:
    """What a monitor would have known about model j when week k starts, averaged over the seeds."""
    seeds = [replay.psi_signals(j, k) for replay in replays]
    return {**{f'psi_{name}': float(np.mean([seed[name] for seed in seeds])) for name in seeds[0]},
            'feature_share': replays[0].drifted_input_share(j, k),
            'confirmed_recall_71': float(np.mean([replay.confirmed_recall(j, k) for replay in replays]))}


def model_pairs(replays: list[Replay], labels: Labels) -> list[dict]:
    """Signals and loss for every pair of model and later week."""
    known = [input_info(end)['known_customer_share_by_day'] for end in replays[0].cut]
    return [{'model': j, 'week': k, 'age': k - j, 'recall': average_recall(replays, j, k),
             'fresh_recall': average_recall(replays, k, k), 'fraud': int(labels.fraud_by_day(week(k)).sum()),
             'known_customers': float(np.mean([known[j][str(week_start(k) + d)] for d in range(7)])),
             **(signals(replays, j, k) if k > j else {})}
            for j in range(WEEKS) for k in range(j, WEEKS)]


def cheapest(results: dict) -> tuple[list[str], str]:
    """Policies whose gap to the best one could be chance, and the one of them that trains least often."""
    close = [name for name, entry in results.items()
             if entry['versus_best']['low'] <= 0 <= entry['versus_best']['high']]
    return close, min(close, key=lambda name: results[name]['mean']['retrainings'])


def run(delay: int) -> dict:
    labels = load_labels()
    replays = [Replay.load(labels, delay, seed) for seed in SEEDS]
    fraud = labels.fraud_by_day(SIMULATED)
    results = policy_results(replays)
    best = add_intervals(results, {name: average_caught_by_day(replays, policy) for name, policy in POLICIES.items()},
                         fraud)
    close, recommended = cheapest(results)
    return {'delay': delay, 'cutoffs': replays[0].cut, 'policies': results, 'best': best,
            'not_distinguishable_from_best': close, 'recommended': recommended,
            'all_schedules': all_schedules(replays, fraud.sum()), 'pairs': model_pairs(replays, labels)}


def show(result: dict) -> None:
    print('delay', result['delay'], 'best', result['best'], 'recommended', result['recommended'],
          result['not_distinguishable_from_best'])
    for name, entry in result['policies'].items():
        mean, gain = entry['mean'], entry['versus_none']
        print(f"{name:12s} n={mean['retrainings']:4.1f} recall={mean['recall']:.4f} "
              f"vs none {gain['difference']:+.4f} [{gain['low']:+.4f},{gain['high']:+.4f}] r71={mean['recall_71']:.4f} "
              f"r81={mean['recall_81']:.4f} blocked={mean['blocked_normal']:.0f} ap={mean['mean_weekly_ap']:.4f}",
              [seed['retrain_weeks'] for seed in entry['seeds']])


if __name__ == '__main__':
    for delay in [int(a) for a in sys.argv[1:]] or DELAYS:
        result = run(delay)
        (OUT / f'result-{delay}.json').write_text(json.dumps(result, indent=1))
        show(result)
