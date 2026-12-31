"""CL1940. Native recovery and direct grading from matched incoming cues."""
from pathlib import Path
import sys
from time import thread_time_ns
import numpy as np

from . import posture_reserve as policy, posture_reserve_teach as teach
from .posture_reserve_teach import PLAN, LOCK, ROOT, BANK
from . import stroke_phase_native as phase
from .stroke_phase_native import read, cpu, digest, pins, study

PILOT = ROOT/'pilot.json.gz'


def cases(panel, files):
    from . import recovery_states as early
    path = phase.ROOT/f'panel_{panel}.json.gz'
    files.update((path, Path(early.__file__)))
    records = read(path)['rows']
    recovery = {}
    for slot in range(4):
        for s, p, start, j, r, _ in early.cases(slot, files):
            if (909, 914)[int(s['index'][0])//24] == panel:
                recovery[p['card']['id'], j] = (s, start)
    for row, (i, (s, p, t, j, req, h)) in zip(records, phase.cases(panel, files), strict=True):
        assert (row['uid'], row['i'], row['j'], row['at']) == (p['card']['id'], i, j, t)
        source, start = recovery.pop((row['uid'], j))
        credit = next(k for k in range(start, t) if p['obs'][k][0])
        assert not np.asarray(p['actions'][credit:t])[:, :5].any()
        ref = np.array(p['obs'][credit][3])
        np.testing.assert_array_equal(ref, p['obs'][t][3])
        f = np.asarray(req['choice']['f'])
        meta = dict(i=i, j=j, uid=row['uid'], start=start, credit=credit, cue=t, f=f.tolist(),
                    base=row['base'], ref=ref.tolist(), origin=np.asarray(p['actions'][start:credit])[:, :5].tolist(),
                    packets=[x[1] for x in p['obs'][credit:t]])
        yield meta, source, s, row, p
    assert not recovery


def actions(model, limits, meta, lags):
    ref, f, base, prefix = [np.asarray(meta[k]) for k in ('ref', 'f', 'base', 'origin')]
    original = np.vstack((prefix, np.zeros((len(meta['packets']), 5))))
    prepared, reserve, first, side = policy.prepare(meta['packets'], limits)
    prep = np.vstack((prefix, prepared))
    restore = policy.rejoin(base, reserve, f, limits)
    treatments = {'base': (original, base), 'merge': (prep, restore)}
    code = None
    if policy.low(f):
        code = model.code(f)
        treatments['late'] = (original, policy.approach(code, ref, limits))
        for lag in lags:
            treatments[str(lag)] = prep, policy.approach(code, ref+reserve, limits, lag)
    else:
        treatments['late'] = (original, base)
        for lag in lags:
            treatments[str(lag)] = (prep, restore)
    assert all(abs(x).max() <= .8 for pair in treatments.values() for x in pair)
    details = dict(first=first, side=side, reserve=reserve.tolist(),
                   code=None if code is None else code.tolist())
    return treatments, details


def model(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import early_reach
    files.update((BANK, PLAN, phase.TRAIN, phase.PRACTICE, phase.SHIFT, body.MODEL,
                  *[Path(m.__file__) for m in (policy, phase, teach, body, early_reach)]))
    z = np.load(BANK)
    return policy.Front(z['keys'], z['codes'])


def pilot():
    from . import interior_contact_native as engine
    files = {Path(__file__), Path(engine.__file__)}
    assert digest(PLAN) == LOCK and not PILOT.exists()
    learner = model(files)
    rows = []
    lags = [0., 1., 2.]
    with engine.court(files) as (limits, deliver, _, checks):
        for meta, source, s, row, p in cases(909, files):
            if not policy.low(meta['f']):
                continue
            plans, details = actions(learner, limits, meta, lags)
            lead = meta['cue']-meta['start']
            trials = {}
            for name in ('base', 'late', '0.0', '1.0', '2.0'):
                rec = deliver(source, s, np.vstack(plans[name]), lead, (0.,))
                if name == 'base':
                    assert not rec['reason'] and rec['grades'][0]['win'] == row['wins'][0][0]
                    np.testing.assert_allclose(rec['history'], [x[2] for x in p['obs'][meta['start']:meta['cue']+1]],
                                               atol=1.e-7, rtol=0.)
                trials[name] = rec
            rows.append(dict(meta=meta, decisions=details, trials=trials))
            print(meta['i'], meta['j'], [rec['reason'] or ('won' if rec['grades'][0]['win'] else
                'hit' if rec['grades'][0]['hit'] else 'miss') for rec in trials.values()], round(cpu(), 2), flush=True)
        study.save(PILOT, dict(rows=rows, limits=limits.tolist(), checks=len(checks), cpu=cpu(), pins=pins(files)))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    pilot()
