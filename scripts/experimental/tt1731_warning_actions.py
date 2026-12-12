"""Pair early alerts with the available physical movement alternatives."""
from pathlib import Path

import numpy as np

from . import tt1730_approach_history as H
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1731_warning_actions')
ALERTS = H.ROOT/'summary.json'
OPTIONS = ROOT.parent/'tt1608_first_motion/summary.json'
RANKED = ROOT.parent/'tt1655_missed_choices/summary.json'
SOURCES = {'1605': ROOT.parent/'tt1607_repeated_cuts/summary.json',
           '1652': ROOT.parent/'tt1654_rapid_options/summary.json'}
NAMES = ('early', 'history', 'snapshot', 'four')


def grade(rows, role):
    fault = np.array([r['fault'] for r in rows], bool)
    possible = np.array([any(r['legal']) for r in rows], bool)
    asked = np.array([r['warn'][role] for r in rows], bool)
    willing = np.array([np.mean(r['legal']) for r in rows])
    return dict(offered=int(asked.sum()), warned=int((asked & fault).sum()),
                recoverable=int((possible & fault).sum()),
                covered=int((asked & possible & fault).sum()),
                displaced_if_none_legal=int((asked & ~possible & ~fault).sum()),
                mean_net_uniform=round(float((willing[asked] - (~fault[asked])).sum()), 3))


def report():
    files = [Path(__file__), ALERTS, OPTIONS, RANKED, *SOURCES.values()]
    alerts = _read(ALERTS)
    options = [r for r in _read(OPTIONS)['rows'] if r['panel'] == '1605']
    ranked = _read(RANKED)['rows']
    rows = {}
    for panel, alternatives in [('1605', options), ('1652', ranked)]:
        cases = []
        for s, a, t in zip(alerts['results'][panel]['rows'], alternatives,
                           _read(SOURCES[panel])['rows'], strict=True):
            assert s['launch'] == a['launch'] == t['launch'] and a['prefix'] == t['prefix']
            assert t['paid'] == (not s['fault'])
            if panel == '1605':
                assert t['paid'] == a['paid']
                # Forty original schedules resumed at +6, without the onset-only treatments.
                legal = a['legal'][1]
            else:
                assert t['paid'] == a['legal'][0]
                legal = a['legal'][1:]
            warn = {name: s['scores'][alerts['roles'].index(name)] > .5 for name in NAMES}
            cases.append(dict(launch=s['launch'], prefix=t['prefix'], warn=warn,
                              fault=s['fault'], legal=legal))
        rows[panel] = cases
    counts = {k: {name: grade(rr, name) for name in NAMES} for k, rr in rows.items()}
    # Hold each earlier value readout fixed. This is a one-shot substitution.
    changed = {}
    for name in NAMES:
        paid = np.array([r['legal'][0] for r in ranked], bool)
        picked = np.array([r['legal'][r['best']] if s['warn'][name] else r['legal'][0]
                           for r, s in zip(ranked, rows['1652'], strict=True)], bool)
        changed[name] = dict(legal=int(picked.sum()), saved=int((~paid & picked).sum()),
                             lost=int((paid & ~picked).sum()))
    return dict(counts=counts, ranked1652=changed, rows=rows,
                pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})


if __name__ == '__main__':
    s = report()
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', s)
    print(s['counts'], s['ranked1652'])
