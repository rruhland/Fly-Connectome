"""CL1513. Offline authority of a bounded change in braking and recovery."""
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import motion_alternative as archive
from .paired_lift_prefix import ROOT, PREFIX, pins

MENU = np.array([(a, b, c, i) for a, b, c in product((0, -6, 6, -12, 12), repeat=3) for i in range(3)])
WEIGHT = np.array([[1, 1, 1], [1, .5, 0], [0, .5, 1]])
RATES = np.arange(-4, 5)
SHIFT = np.arange(-12, 13)


def targets(cut, stop, k, menu):
    """Smooth interpolation. A delayed cue receives only the remaining targets."""
    times = np.arange(cut, stop)[:, None]
    left = np.array([min(cut-1, k-3), k-2, k+1, k+4])
    right = np.array([k-2, k+1, k+4, k+8])
    phase = np.clip((times-left)/(right-left), 0., 1.)
    basis = -np.diff(phase**2*(3-2*phase), axis=1)
    return (menu[:, :3] @ basis.T)[:, :, None]*WEIGHT[menu[:, 3], None, :]


def bounds(base, origin, cut, stop, k):
    x = base[cut-2:stop, 1:4]
    d = np.diff(x, axis=0)[1:]
    dd = np.diff(x, n=2, axis=0)
    limit = np.maximum(abs(dd), np.where(np.arange(cut, stop)[:, None] < k, 7, 4))
    lo = np.maximum(-34, origin[1:4]-34)
    hi = np.minimum(34, origin[1:4]+34)
    # State is (added position, added step). Only keep states with some legal
    # continuation to zero added position on the final active write.
    pos = x[2:, :, None]+SHIFT
    ok = ((pos >= lo[:, None]) & (pos <= hi[:, None]))[:, :, :, None]
    ok = ok & (np.abs(d[:, :, None]+RATES) <= 8)[:, :, None, :]
    ok[-1, :, SHIFT != 0, :] = False
    nxt = SHIFT[:, None]+RATES
    valid = abs(nxt) <= 12
    idx = np.clip(nxt, -12, 12)+12
    for j in range(len(ok)-1, 0, -1):
        possible = ok[j][:, idx, np.arange(9)] & valid
        legal = abs(dd[j, :, None, None]+RATES-RATES[:, None]) <= limit[j, :, None, None]
        ok[j-1] &= np.any(possible[:, :, None, :] & legal[:, None, :, :], axis=-1)
    return ok, dd, limit


def edit(base, origin, cut, stop, k, menu=MENU):
    out = np.broadcast_to(base, (len(menu), *base.shape)).copy()
    if cut is None or k is None or cut >= stop-1:
        return out
    assert cut >= 2 and stop < len(base)
    ok, dd, limit = bounds(base, origin, cut, stop, k)
    goals = targets(cut, stop, k, menu)
    x = v = np.zeros((len(menu), 3), int)
    for j, valid in enumerate(ok):
        at = x[:, :, None]+RATES
        acc = dd[j]+np.zeros_like(x)
        legal = abs(acc[:, :, None]+RATES-v[:, :, None]) <= limit[j, :, None]
        legal &= (abs(at) <= 12) & valid[np.arange(3)[:, None], np.clip(at+12, 0, 24), np.arange(9)]
        assert legal.any(axis=2).all()
        error = abs(at-goals[:, j, :, None])
        v = np.argmin(np.where(legal, error, np.inf), axis=2)-4
        x = x+v
        out[:, cut+j, 1:4] += x
    residual = out[:, :, 1:4]-base[:, 1:4]
    assert np.max(abs(residual)) <= 12 and np.max(abs(np.diff(residual, axis=1))) <= 4
    assert not residual[:, stop-1:].any() and not residual[:, :cut].any()
    assert np.max(abs(out)) <= 34 and np.max(abs(out-origin)) <= 34
    assert np.max(abs(np.diff(out, axis=1))) <= 8
    assert np.all(abs(np.diff(out[:, cut-2:stop, 1:4], n=2, axis=1)) <= limit)
    return out


def grade(h, deadline):
    """First dimension is stress, second dimension is movement, third is impact."""
    n = np.array([archive.history.runs(a) for a in h])
    pair = h[:, :, 1:3]
    before = (pair[:, :, :, 3] < deadline).all(axis=(0, 2))
    retain = (n >= n[:, :1]).all(axis=0)
    power = (n.min(axis=0) >= 2) & before & retain
    radius = np.where(pair[:, :, 1, 3] > 0, pair[:, :, 1, 2], .076).max(axis=0)
    center = power & (pair[:, :, :, 2].max(axis=(0, 2)) <= .066) & (radius <= radius[0])
    return n, power, center


def search(r, result, which):
    base = np.array(r['commands'][0])
    p = np.array(r['params'])
    tape = edit(base, p[110:115], r[which], r['stop'], r['k'])
    _, ids = np.unique(tape[:, :, 1:4].reshape(len(tape), -1), axis=0, return_index=True)
    ids.sort()
    assert ids[0] == 0 and (tape[0] == base).all()
    shots = tape[ids]
    h = result(shots)
    n, power, center = grade(h, (p[107]+r['stop'])/30)
    jerk = np.sum(np.diff(shots[:, r['start']-1:r['stop']+1], n=3, axis=1)**2, axis=(1, 2))
    small = abs(shots-base).sum(axis=(1, 2))
    rank = np.lexsort((ids, small, jerk, ~center))
    index = rank[0] if n[:, 0].min() < 2 and center.any() else 0
    return dict(menu=MENU[ids[index]].tolist(), unique=len(ids), power=int(power.sum()), centered=int(center.sum()),
                robust=int((n.min(axis=0) >= 2).sum()), factual=int((n[0] >= 2).sum()))


def motion(p, tape, start, stop):
    value = archive.monitor(p, tape, start, stop)
    q = archive.measured(p, tape)
    for key, track in [('measured', q[start:stop+1]), ('issued', archive.STEP*tape[start-1:stop])]:
        rapid = 0
        for velocity in (np.diff(track, axis=0)*30).T:
            i = np.flatnonzero(abs(velocity) > 3.)
            turns = i[1:][np.diff(np.sign(velocity[i])) != 0]
            rapid += int((np.diff(turns) <= 3).sum())
        value[key]['rapid'] = rapid
    return value


def simulate(sim, r):
    params = list(archive.conditions(r, np.array(r['original'])))

    def run(tapes):
        hits = np.stack([sim(p, tapes) for p in params])
        impact = hits[:, :, 0, :][:, :, [0, 2, 3, 4]]
        assert (impact == impact[:, :1]).all()
        return hits
    return run


def evaluate(sim, r, other):
    base = np.array(r['commands'][0])
    p = np.array(r['params'])
    selected = np.array(r['search']['early']['menu'])
    late = np.array(r['search']['late']['menu'])
    menu = np.stack((MENU[0], selected, selected*[-1, -1, -1, 1], other))
    u = edit(base, p[110:115], r['early'], r['stop'], r['k'], menu)
    v = edit(base, p[110:115], r['late'], r['stop'], r['k'], late[None])
    commands = np.concatenate([u, v])
    h = simulate(sim, r)(commands)
    deadline = (p[107]+r['stop'])/30
    n, _, center = grade(h, deadline)
    def pack(i):
        a = h[:, i, 1:3]
        return dict(runs=n[:, i].tolist(), centered=bool(center[i]),
            strict_radius=bool((a[:, 1, 2].max() < h[:, 0, 2, 2].max()) and center[i]),
            nominal=h[0, i, h[0, i, :, 3] > 0].tolist(), stress=a.tolist(),
            after=int((h[0, i, 1:1+n[0, i], 3] >= deadline).sum()),
            pitch=commands[i, r['start']:r['stop'], 1:4].tolist(),
            motion=motion(p, commands[i], r['start'], r['stop']))
    options = {key: pack(i) for i, key in enumerate(['archive', 'early', 'reverse', 'exchange', 'late'])}
    for key in ('early', 'late'):
        record = options[key]
        if r['search'][key]['menu'] != MENU[0].tolist():
            assert record['centered']
    return {**{key: r[key] for key in ('seed', 'group', 'offer', 'start', 'stop', 'early', 'late', 'k', 'search')},
            'options': options, 'other': other}


def main():
    from . import sliding_impact as fork
    source = json.loads(PREFIX.read_bytes())
    assert pins([Path(p) for p in source['pins']]) == source['pins']
    panels = {}
    with fork.runtime() as sim:
        for panel, sample in source['panels'].items():
            rows = sample['rows']
            for r in rows:
                r['search'] = {key: search(r, simulate(sim, r), key) for key in ('early', 'late')}
                if archive.cpu_time() > 125:
                    raise RuntimeError('Budget')
            table = {(r['group'], r['offer']): r['search']['early']['menu'] for r in rows}
            panels[panel] = [evaluate(sim, r, table[((r['group']+1)%4, r['offer'])]) for r in rows]
            for key in ('archive', 'early', 'late', 'reverse', 'exchange'):
                values = [r['options'][key] for r in panels[panel]]
                print(panel, key, 'robust pairs', sum(min(x['runs']) >= 2 for x in values),
                      'centered retained', sum(x['centered'] for x in values), archive.cpu_time(), flush=True)
    files = [PREFIX, Path(__file__), Path(archive.motion.__file__), Path(archive.history.__file__)]
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=panels, pins=pins(files), cpu=archive.cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
