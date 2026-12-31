"""CL1964. Physical access with advance information. Never used by a player."""
from pathlib import Path
import sys
import numpy as np

from . import rally_rebuild_front_fit as teacher
from .rally_rebuild_front_fit import ROOT, PLAN, LOCK, TRAJECTORIES, SHIFT, pins, read, cpu
from .rally_rebuild_pilot import compare, store, setup
from .free_intercept import ramp

STARTS = ('before', 'receipt', 'later', 'late', 'sight')
LEADS = (-12, 0, 8, 16, None)


def early(m, start, mode):
    return m['first'] if mode is None else max(start, min(m['first'], m['credit']+mode))


def schedule(m, start, p, limits, solution, mode, lag=0., duration=4., direction=None):
    """Fixed endpoint, contrast available shoulder time alone."""
    end = m['t']
    onset = early(m, start, mode)
    turn = m['first'] if direction is None else early(m, start, direction)
    begins = np.array([turn, onset, turn, turn, turn])
    ref = np.array([p['obs'][k][3][i] for i, k in enumerate(begins)])
    step, lo, hi = limits
    t = end+solution[10]-begins
    q, v = solution[:5], solution[5:10]
    index = np.arange(start, end+47)[:, None]-begins
    a = ramp(index, 2.)
    b = ramp(index-t+duration+2., 4.)
    c = ramp(index-t-1., 4.)
    speed = (q+(lag-duration)*v-ref)/(t-duration-1.)
    planned = ref+(a-b)*speed+(b-c)*v
    raw = np.diff(np.clip(planned, lo, hi), axis=0)/step
    base = np.pad(np.array(p['actions'][start:end])[:, :5], ((0, 46), (0, 0)))
    return np.where(index[:-1] >= 0, np.clip(raw, -.8, .8), base)


def trials(m, p, start, limits, target):
    plans = {}
    for name, delta in zip(STARTS, LEADS):
        for label, lag, span in (('zero', 0., 4.), ('one', 1., 4.), ('short', 0., 2.)):
            plans[name+'_'+label] = schedule(m, start, p, limits, target, delta, lag, span)
    plans['advance'] = schedule(m, start, p, limits, target, -12, direction=0)
    return plans


def report(row):
    def result(b):
        if b['reason']:
            return '!'
        status = b['grades']
        if all(g['win'] for g in status):
            return 'S'
        return 'W' if status[0]['win'] else '+' if status[0]['hit'] else '-'
    labels = ''.join(result(row['branches'][i]) for i in row['index'].values())
    print(row['m']['i'], row['m']['j'], labels, round(cpu(), 2), flush=True)


def run(panel):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import high_window_native as native, interior_contact_native as engine
    assert panel in (909, 914) and pins([PLAN])[str(PLAN)] == LOCK
    dest = ROOT/f'trial_{panel}.json.gz'
    assert not dest.exists()
    files = {PLAN, TRAJECTORIES, SHIFT, body.MODEL, Path(__file__), *[Path(m.__file__)
             for m in (engine, native, native.paths, teacher, body)]}
    archive = {(m['uid'], m['j']): m for m in read(TRAJECTORIES)['rows']
               if m['panel'] == panel and not m['won']}
    arm, shift = body.Arm(), np.load(SHIFT)['shift']
    ordinary, _, _ = setup(files)
    rows = []
    with engine.court(files) as (limits, deliver, _, checks):
        for m, p, s, origin, start in native.recovery(panel, files):
            if m['won'] or m['f'][1] <= 1.2:
                continue
            record = archive.pop((m['uid'], m['j']))
            target = teacher.solve(arm, shift, limits, record)
            ref = np.array(record['ref'])
            prefix = np.asarray(p['actions'][start:m['t']])[:, :5]
            tapes = dict(base=np.vstack((prefix, ordinary(m, ref, limits))))
            tapes.update(trials(m, p, start, limits, target))
            details = dict(target=target.tolist(), onset=[early(m, start, k) for k in LEADS])
            row = compare(m, p, s, origin, start, tapes, details, deliver)
            report(row)
            rows.append(row)
        assert not archive and len(rows) == {909: 6, 914: 8}[panel]
        store(dest, files, rows=rows, limits=limits.tolist(), checks=len(checks))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run(int(sys.argv[1]))
