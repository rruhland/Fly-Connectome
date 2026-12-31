"""CL1940. A lateral bias before any inward reading, both signs for diagnosis."""
from pathlib import Path
import sys
import numpy as np

from . import posture_reserve_native as native
from .posture_reserve_native import ROOT, policy, cpu, digest, pins, study

EXTRA = ROOT/'practice.json.gz'


def move(start, ordinary, limits, bias, credit, packets):
    """Start moving during recovery. Align the rest to legal receipt."""
    step = limits[0]
    ref = start.copy()
    target = ordinary+np.array([bias, .68, 1.15, -.08, .25*np.sign(bias)])
    writes = []
    for _ in range(credit):
        u = np.clip((target-ref)/step, -.48, .48)
        writes.append(u)
        ref += u*step
    first, side = None, 0
    for t, x in enumerate(packets):
        if first is None and x is not None and x[4] < -.85:
            first = t
            if t <= 14 and x[2] < 1.12 and x[1] < 1.2:
                side = int(np.sign(x[0]+.6*x[3]))
        if first is None and t < 14:
            goal = target
        elif side and t-first < 9 and side*bias >= 0:
            goal = ordinary+np.array([1.15*side, .75, 1.36, -.07, .87*side])
        else:
            goal = ordinary
        u = np.clip((goal-ref)/step, -.65, .65)
        writes.append(u)
        ref += u*step
    return np.array(writes), ref, first, side


def propose(learner, limits, meta, bias, lags):
    start, ordinary, base, f = map(lambda key: np.array(meta[key]), ('initial', 'ref', 'base', 'f'))
    prep, ref, first, side = move(start, ordinary, limits, bias, meta['credit']-meta['start'], meta['packets'])
    merge = policy.rejoin(base, ref-ordinary, f, limits)
    code = learner.code(f) if policy.low(f) else None
    actions = {'merge': np.vstack((prep, merge))}
    for lag in lags:
        strike = policy.approach(code, ref, limits, lag) if code is not None else merge
        actions[str(lag)] = np.vstack((prep, strike))
    return actions, dict(first=first, side=side, ref=ref.tolist(), code=None if code is None else code.tolist())


def practice():
    from . import interior_contact_native as engine
    files = {Path(__file__), Path(native.__file__), Path(engine.__file__), native.PILOT}
    learner = native.model(files)
    rows = []
    assert not EXTRA.exists()
    with engine.court(files) as (limits, deliver, _, checks):
        for meta, source, s, row, p in native.cases(909, files):
            if not policy.low(meta['f']):
                continue
            meta.update(initial=p['obs'][meta['start']][3])
            lead = meta['cue']-meta['start']
            trials = {}
            for bias in (.0, .55, -.55, .85, -.85):
                if bias*meta['f'][0] < 0:
                    continue
                actions, details = propose(learner, limits, meta, bias, (0., 1., 2.))
                for k, plan in actions.items():
                    if k == 'merge':
                        continue
                    rec = deliver(source, s, plan, lead, (0.,))
                    trials[f'{bias}/{k}'] = rec
            rows.append(dict(meta=meta, trials=trials))
            print(meta['i'], meta['j'], [rec['reason'] or ('W' if rec['grades'][0]['win'] else
                'h' if rec['grades'][0]['hit'] else '-') for rec in trials.values()], round(cpu(), 2), flush=True)
        study.save(EXTRA, dict(rows=rows, limits=limits.tolist(), checks=len(checks), cpu=cpu(), pins=pins(files)))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    practice()
