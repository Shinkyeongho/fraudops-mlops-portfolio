"""Experiment C: which approval rule foresees the next three weeks?"""

import numpy as np

from study.labels import candidate_scores, load_labels
from study.periods import SEEDS, all_cutoffs
from study.trust.pairs import RULES, compare, decide

GAPS = (7, 14, 28, 56)          # the old model is this many days older
LAST_DAY = 182


def compare_pairs() -> list[dict]:
    labels, cutoffs, pairs = load_labels(), all_cutoffs(), []
    for new in cutoffs:
        if new + 42 > LAST_DAY:
            continue
        for gap in GAPS:
            if new - gap not in cutoffs:
                continue
            for seed in SEEDS:
                result = compare(labels, candidate_scores(new, seed), candidate_scores(new - gap, seed), new)
                pairs.append({'new': new, 'gap': gap, 'seed': seed, 'gate_difference': result.difference,
                              'low': result.low, 'high': result.high, **decide(result),
                              'future_new': result.future_new, 'future_old': result.future_old})
    return pairs


def summarize(pairs: list[dict], rule: str) -> dict:
    """How often the rule was right about the following three weeks."""
    good = [pair for pair in pairs if pair['future_new'] > pair['future_old']]
    bad = [pair for pair in pairs if pair['future_new'] <= pair['future_old']]
    return {'pairs': len(pairs), 'good': len(good), 'bad': len(bad), 'accepted': sum(pair[rule] for pair in pairs),
            'bad_accepted': sum(pair[rule] for pair in bad), 'good_blocked': sum(not pair[rule] for pair in good),
            'future_recall': float(np.mean([pair['future_new'] if pair[rule] else pair['future_old']
                                            for pair in pairs])),
            'best_possible': float(np.mean([max(pair['future_new'], pair['future_old']) for pair in pairs]))}


def summary_table(pairs: list[dict]) -> dict:
    groups = {'all': pairs, **{gap: [pair for pair in pairs if pair['gap'] == gap] for gap in GAPS}}
    return {f'{rule}/{name}': summarize(group, rule) for rule in RULES for name, group in groups.items() if group}


def run() -> dict:
    pairs = compare_pairs()
    summary = summary_table(pairs)
    for rule in RULES:
        print(rule, summary[f'{rule}/all'], flush=True)
    return {'pairs': pairs, 'summary': summary}
