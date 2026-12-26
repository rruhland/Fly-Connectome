"""CL1610. Restore response-dependent preparation from each last commanded pose."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import ready_drive_play as active
from .ready_drive_play import ROOT, MODES, prep, fit, audit, STEP, src, ref, law, fork


def intermediate(last, final):
    """CL1170. Project onto pitch targets reachable in the first 30 writes."""
    u = last[1:4]
    lo, hi = max(-18, u.max()-30), min(18, u.min()+30)
    target = final.copy()
    if lo <= hi:
        target[1:4] = np.clip(target[1:4], lo, hi)
    else:
        target[1:4] = np.clip(target[1:4], u-30, u+30)
    return target


def coordinate(goal, previous, encoder):
    """CL808. Reproduce JS round-to-positive-infinity on ties in counts."""
    remain = goal-previous
    longest = abs(remain).max()
    if not longest:
        return previous.copy()
    leading = np.sign(remain)*(previous-encoder) >= 6
    step = np.where(leading | (longest <= 4), 1, 2)
    return previous+np.floor(remain*step/longest+.5)


def recover(p, last, target):
    p = p.copy()
    p[110:115] = last
    u = np.repeat(last[None], 61, axis=0)
    mid = intermediate(last, target)
    for i in range(60):
        goal = mid if i < 30 else target
        if np.array_equal(u[i], goal):
            u[i+1] = goal
            continue
        # The duplicate hold is ignored. Obtain q[i] before issuing u[i+1].
        q = audit.archive.measured(p, u[1:i+2])[i]
        u[i+1] = coordinate(goal, u[i], np.floor(q/STEP+.5))
    assert np.array_equal(u[30], mid) and np.array_equal(u[-1], target)
    assert abs(np.diff(u, axis=0)).max() <= 2 and abs(u).max() <= 34
    encoders = np.floor(audit.archive.measured(p, u[1:])/STEP+.5)
    return u, encoders


def verify(e, z):
    u, q, _ = prep.preparation(e, z)
    p = np.array(e['r']['params'])
    last = np.array(z['idle'][-1]['issued'])/STEP
    goal = np.array(z['prefix']['origin'])/STEP
    logged = np.array([t['issued'] for t in z['prefix']['prep']])/STEP
    a, x = recover(p, last, goal)
    np.testing.assert_array_equal(a[1:], logged)
    np.testing.assert_array_equal(x[:, 1:4], q[0])
    b, y = recover(active.exchange(p), last, goal)
    return dict(seed=z['seed'], panel=e['panel'], changed=bool((a != b).any()),
                visible=bool((x[:, 1:4] != y[:, 1:4]).any()))


def restore(layout, batch, original, prior, w, sim):
    players = {k:active.Player(k, prior) for k in MODES}
    last = {k:np.array(batch[0][1]['idle'][-1]['issued'])/STEP for k in MODES}
    for j, (e, z) in enumerate(batch):
        r = e['r']
        arm = layout[j//2]
        p = active.exchange(r['params']) if arm else np.array(r['params'])
        goal = np.array(z['prefix']['origin'])/STEP
        before = np.array([t['issued'] for t in [z['idle'][-1], *z['prefix']['prep']]])/STEP
        u0, q0, _ = prep.preparation(e, z)
        baseline = original[e['panel'], z['seed'], layout]
        offered, changed = [], {}
        for name, player in players.items():
            u, q = recover(p, last[name], goal)
            for_arm, reader = u[:, 1:4], q[:, 1:4]
            a, body = active.issue(player, for_arm, reader, e, z, w, p)
            last[name] = a[-1]
            changed[name] = dict(initial=bool((u[0]!=before[0]).any()),
                commands=bool((for_arm!=u0).any()), encoders=bool((reader!=q0[arm]).any()),
                stationary=bool((for_arm==for_arm[0]).all()), u=u.astype(int).tolist(),
                q=reader.astype(int).tolist())
            offered.append((a, body))
        tapes = np.stack([a for a, _ in offered])
        y = sim(p, tapes, law.calibration(e['panel'], p[109], 2., 0.))
        hits = fit.prev.count(y, e['deadline'])
        table = {}
        for i, name in enumerate(MODES):
            a, body = offered[i]
            record = active.record(y[i], hits[i], p, a, e, body)
            saved = baseline['table'][name]
            if record['commands']==saved['commands']:
                assert record['contacts']==saved['contacts'] and record['hits']==saved['hits']
            if name in ('fixed', 'latest', 'local'):
                assert all(saved[k]==v for k, v in record.items())
            record['ready'] = changed[name]
            table[name] = record
        yield dict(seed=z['seed'], group=r['group'], panel=e['panel'], offer=j, arm=arm, layout=layout,
                   start=r['start'], stop=e['stop'], table=table)


def main():
    old_path = ROOT/'results.json.gz'
    previous = json.loads(gzip.decompress(old_path.read_bytes()))
    files = [Path(k) for k in previous['pins']]
    assert src.pins(files) == previous['pins']
    files += [old_path, ROOT/'RETURN.md', Path(__file__), *[Path(__file__).with_name(k+'.cjs')
              for k in ('execution_memory', 'return_motion', 'session_play', 'ready_span', 'remount_play')]]
    original = {(r['panel'], r['seed'], tuple(r['layout'])):r for r in previous['rows']}
    w = np.array(json.loads((ROOT/'fit.json').read_bytes())['model']['w'])
    prior = active.brake.response.Profile().model.w.copy()
    batches = list(prep.mem.dataset(files))
    checked = [verify(e, z) for _, b in batches for e, z in b]
    assert len(checked) == 48
    rows = []
    with law.runtime(fork) as sim:
        for panel, batch in batches:
            for order in prep.mem.ARMS:
                rows.extend(restore(order, batch, original, prior, w, sim))
            print(panel, rows[-1]['group'], ref.job.cpu(), flush=True)
    stats = {}
    for name in MODES:
        stats[name] = active.summarize(rows, name)
        paired = [(r['table'][name], original[r['panel'], r['seed'], r['layout']]['table'][name])
                  for r in rows]
        diff = np.array([a['hits']-b['hits'] for a, b in paired])
        stats[name]['versus_fixed_preparation'] = dict(
            gain=int(np.maximum(0, diff).sum()), loss=int(np.maximum(0, -diff).sum()),
            play=sum(a['commands'] != b['commands'] for a, b in paired),
            **{k:sum(a['ready'][k] for a, b in paired) for k in
               ('initial', 'commands', 'encoders', 'stationary')})
        print(name, stats[name]['total'], stats[name]['versus_fixed_preparation'])
    with (ROOT/'return.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(verified=checked, pins=src.pins(files),
            stats=stats, rows=rows, cpu=ref.job.cpu()), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
