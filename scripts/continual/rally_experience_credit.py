"""CL1888. One-step feedback omission and simpler learning controls."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_experience as policy, rally_experience_score as score
from .rally_experience import ROOT, TRIALS, REPORT, STATES, PRIOR
from .rally_reuse_screen import digest, pins, read

PLAN = ROOT/'CREDIT.md'
LOCK = '9462e56525f706494b03bc83eb8e60d29accb57e3d0827ba64af0cd0d6e28d2d'
OUT = ROOT/'credit.json'
SIMPLE = ('cycle_left', 'cycle_right', 'table', 'constant_left', 'constant_right')


def receipt(row, stream, k):
    index = k+(3 if stream == 'clean' else 0)
    return dict(k=k, index=index, legal=row['wins'][0][index],
                stable=all(w[index] for w in row['wins']))


def baseline(rows, stream, role, curve):
    if role not in SIMPLE:
        raise ValueError(role)
    step = 1 if role.endswith('left') else -1
    k = step % 3 if role.startswith('constant') else 0
    model = policy.Belief(lambda offsets: curve[2+np.rint(offsets/.05).astype(int)])
    for row in rows:
        a = receipt(row, stream, k)
        yield a
        if role == 'table':
            model.observe(STATES-STATES[k], a['legal'])
            k = model.choose()
        elif role.startswith('cycle') and not a['legal']:
            k = (k+step) % 3


def omit(previous):
    # An uninformative receipt preserves beliefs apart from hazard mixing.
    return int(np.argmax(.95*np.array(previous['pre'])+.05*PRIOR))


def credit(rows, stream, history):
    contrasts = []
    for i in range(1, len(rows)):
        prev, r = history[i-1], rows[i]
        full = receipt(r, stream, history[i]['k'])
        alternative = receipt(r, stream, omit(prev))
        contrasts.append(dict(game=r['game'], leg=r['leg'], from_win=prev['legal'],
                              between=rows[i-1]['game'] != r['game'],
                              switch=rows[i-1]['game']//8 != r['game']//8,
                              changed=full['k'] != alternative['k'],
                              delta=int(full['legal'])-int(alternative['legal']),
                              stable=int(full['stable'])-int(alternative['stable'])))
    def totals(group):
        return dict(n=len(group), changed=sum(r['changed'] for r in group),
                    gained=sum(r['delta'] == 1 for r in group),
                    lost=sum(r['delta'] == -1 for r in group),
                    stable_gained=sum(r['stable'] == 1 for r in group),
                    stable_lost=sum(r['stable'] == -1 for r in group))
    return dict(all=totals(contrasts), wins=totals([r for r in contrasts if r['from_win']]),
                faults=totals([r for r in contrasts if not r['from_win']]),
                within=totals([r for r in contrasts if not r['between']]),
                between=totals([r for r in contrasts if r['between']]),
                switch=totals([r for r in contrasts if r['switch']]),
                changes=[r for r in contrasts if r['changed']])


def main():
    if OUT.exists():
        raise FileExistsError('CL1888 secondary audit exists')
    assert digest(PLAN) == LOCK
    report = json.loads(REPORT.read_text())
    assert all(digest(f) == h for f, h in report['pins'].items())
    data = read(TRIALS)
    assert all(digest(f) == h for f, h in data['pins'].items())
    curve = (.5+np.asarray(report['practice']))/160.
    records = {}
    for panel, streams in report['panels'].items():
        held = [r for r in data['rows'] if r['panel'] == int(panel)]
        record = records[panel] = {}
        for stream, values in streams.items():
            learner = values['trajectory']
            checks = {}
            for role in SIMPLE:
                alt = list(baseline(held, stream, role, curve))
                checks[role] = dict(legal=sum(a['legal'] for a in alt),
                                    stable=sum(a['stable'] for a in alt),
                                    carry_vs=score.paired(held, learner, alt))
            record[stream] = dict(controls=checks, omit=credit(held, stream, learner),
                                  vs_best=min(r['carry_vs']['net'] for r in checks.values()))
    results = dict(records=records, table=curve.tolist(), cpu=process_time(),
                   pins=pins({Path(__file__), PLAN, REPORT}))
    with OUT.open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
