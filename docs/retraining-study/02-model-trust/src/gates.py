"""Experiments B, C, E and F on the saved scores. Each one writes gates-<letter>.json.

b  how stable is an approval?                       study/trust/experiments/stability.py
c  which approval rule foresees the next weeks?     study/trust/experiments/rules.py
e  what if serving builds other customer keys?      study/trust/experiments/mixed_keys.py
f  does the verdict flip at own cut-offs?           study/trust/experiments/own_cuts.py

Usage: gates.py b c e, then faults.py judge, then gates.py f
"""

import json
import sys

from study.folders import OUT
from study.trust.experiments import mixed_keys, own_cuts, rules, stability

EXPERIMENTS = {'b': stability.run, 'c': rules.run, 'e': mixed_keys.run, 'f': own_cuts.run}

if __name__ == '__main__':
    for name in sys.argv[1:]:
        result = EXPERIMENTS[name]()
        (OUT / f'gates-{name}.json').write_text(json.dumps(result, indent=1))
