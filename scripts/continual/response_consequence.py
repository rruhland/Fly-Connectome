"""CL1654. Diagnose the direct influence of a shared body estimate on pitch."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import cross_axis

ROOT = Path('artifacts/cl1654_response_consequence')
LOCK = '6a60f4e0abdb3a19d5508f4f562e0ba3bb367b55854b277b06ae532b345914af'
SRC = ROOT.parent / 'cl1652_gap_transfer'
ARM = ROOT.parent / 'cl952_body_recheck/priors.json'
ACTOR = ROOT.parent / 'cl1386_return_play/policy.json'
FOLLOW = ROOT.parent / 'cl1398_gradual_drive/fit.json'
STEP = cross_axis.STEP
MODES = ('carry', 'reset', 'fixed')
TESTS = {'past': (0, 1), 'total': (0, 2), 'current': (1, 2), 'range': (3, 4)}
STAGES = ('estimate', 'normalized', 'analog', 'rounded', 'speed', 'accel',
          'blend', 'transition', 'travel', 'brake', 'age')


def readout(t, u, v, origin, body, weights):
    """Apply scalar monotone stages in parallel to alternative body inputs.

    Only current optical variables and bounded command history are used.
    """
    c, o = t['choice'], t['opening']
    new = t.get('renewed')
    follow = new is not None or c['period'] is not None
    h = new['h'] if new else c['h']
    w, z = weights[int(follow)], weights[2]
    ratio = np.clip((c['ratio'] - .61) / .09, -2., 2.)
    speed = (o['rise'] / o['ratio'] - 2.1) / .35
    basis = np.exp(-.5 * ((np.arange(-9, 10, 2) - h) / 1.75) ** 2)
    a, b, d, gain = w[:40].reshape(4, 10) @ basis
    normalized = np.clip((body - .45) / .32, -1.5, 1.5)
    common = a + b * ratio + d * np.clip(speed, -2., 2.) + w[40] * u.mean() / 18
    analog = common + normalized * gain + w[41] * (u - u.mean()) / 12 + w[42] * v / 8
    if h < -10:
        analog = np.zeros_like(body)
    rounded = np.floor(analog + .5)
    speed_step = np.clip(rounded, -8, 8)
    accel = np.clip(speed_step, v - 7, v + 7) if h >= -10 else np.zeros_like(body)
    alpha = 1. / (1. + np.exp(-np.clip(z[:4] @ [1., h, ratio, speed], -35., 35.)))
    back = -z[5] * u + z[6] * v - z[7] * u.mean()
    blend = np.floor(alpha * accel + (1 - alpha) * back + .5)
    lim = 4 if follow else 7
    transition = np.clip(blend, np.maximum(-8, v - lim), np.minimum(8, v + lim))
    travel = np.clip(u + transition, -34, 34) - u

    def capacity(room):
        return np.minimum(8, np.minimum(room, (room + 4) // 2))
    brake = np.clip(travel, -capacity(34 + u + np.minimum(0, origin)),
                    capacity(34 - u - np.maximum(0, origin)))
    out = np.clip(brake, -4, 4) if t['visionBound']['age'] > .120 - 1 / 30 else brake
    return np.stack([body, normalized, analog, rounded, speed_step, accel, blend,
                     transition, travel, brake, out], axis=1)


def models(prior):
    return [cross_axis.Response(prior, 'ordinary') for _ in MODES]


def replay(history, role, prior, weights):
    """Each model learns from the same unaltered measured trajectory."""
    observers = models(prior)
    output = []
    owner = MODES.index(role)
    for r in history:
        observers[1] = cross_axis.Response(prior, 'ordinary')
        origin = np.asarray(r['prefix']['origin'][1:4]) / STEP
        u = v = np.zeros(3)
        taps = np.zeros((3, 8))
        last = None
        was_active = False
        rows = []
        for t in r['trace']:
            active = t['started'] and not t['stopped']
            issued = np.asarray(t['issued'][1:4]) / STEP - origin
            error = None
            if t['started']:
                q = np.asarray(t['encoder'])
                if last is not None:
                    change = q - last
                    if active and was_active:
                        error = np.array([abs(a.predict(taps) - change) for a in observers]) / STEP
                    for a in observers[:2]:
                        a.update(taps, change)
                last = q
            if t['choice']:
                assert active
                body = np.stack([a.w.reshape(3, 8)[:, :3].sum(axis=1) for a in observers])
                np.testing.assert_allclose(body[owner], t['choice']['body'], atol=1.e-8, rtol=0.)
                candidates = np.vstack([body, np.full(3, -.03), np.full(3, .93)])
                stages = readout(t, u, v, origin, candidates, weights)
                for idx, receipt in [(-3, t['braking']['raw']), (-2, t['visionBound']['raw']),
                                     (-1, t['visionBound']['adjusted'])]:
                    np.testing.assert_array_equal((u + stages[owner, idx]) * STEP, receipt)
                np.testing.assert_array_equal(stages[owner, -1], issued - u)
                assert np.all(stages[:3, -1] >= np.min(stages[3:, -1], axis=0))
                assert np.all(stages[:3, -1] <= np.max(stages[3:, -1], axis=0))
                diff = {k: np.abs(stages[a] - stages[b]) for k, (a, b) in TESTS.items()}
                rows.append(dict(i=t['i'], time=t['obs']['now'], error=error, body=body,
                                 rates=stages[:, -1], renewed=bool(t.get('renewed')),
                                 delta=diff))
            else:
                np.testing.assert_array_equal(issued, u)
            v = issued - u
            u = issued
            if t['started']:
                taps[:, 1:] = taps[:, :-1].copy()
                taps[:, 0] = v * STEP
            was_active = active
        output.append(rows)
    return output


def hits(contacts, expiry, mm=45):
    streak = 0
    for c in contacts[1:]:
        if c['speed'] <= .05 or c['rise'] < mm / 1000 or c['time'] >= expiry:
            break
        streak += 1
    return streak


def contact_data(r):
    expiry = next((t['obs']['now'] for t in r['trace'] if t['stopped']), None)
    end = expiry if expiry is not None else float('inf')
    contacts = r['contacts']
    assert hits(contacts, end) == hits(contacts, float('inf'))
    return dict(expiry=expiry, hits=[hits(contacts, end, mm) for mm in (40, 45, 50)],
                contacts=[dict(time=h['time'], speed=1000 * h['speed'], radius=1000 * h['radius'],
                               rise=1000 * h['rise'], live=h['time'] < end) for h in contacts[:3]])


def comparisons(x, y):
    """Full-stream consequences, kept distinct from a controlled single write."""
    pair = [x, y]
    starts = [np.array(r['prefix']['origin'][1:4]) for r in pair]
    sets = [r['trace'] for r in pair]
    assert [t['i'] for t in sets[0]] == [t['i'] for t in sets[1]]
    times = np.array([t['obs']['now'] for t in sets[0]])
    np.testing.assert_array_equal(times, [t['obs']['now'] for t in sets[1]])
    tapes = [np.asarray([t['issued'][1:4] for t in s]) for s in sets]
    rates = np.stack([np.diff(tape, axis=0, prepend=o[None]) / STEP
                      for tape, o in zip(tapes, starts, strict=True)])
    measured = np.stack([[t['measured'][1:4] for t in s] for s in sets])
    shift = np.max(abs(measured[0] - measured[1]), axis=1)
    changed = np.flatnonzero((rates[0] != rates[1]).any(axis=1))
    j = changed[0] if changed.size else None
    same = all(x[k] == y[k] for k in ('warm', 'idle', 'prefix'))
    exact = same and all(a[k] == b[k] for a, b in zip(*sets, strict=True)
                         if j is None or a['obs']['now'] <= times[j]
                         for k in ('obs', 'encoder', 'measured'))
    impacts = {}
    for k in (1, 2):
        if min(len(r['contacts']) for r in pair) <= k:
            continue
        a, b = (r['contacts'][k] for r in pair)
        at = min(a['time'], b['time'])
        before = times < at
        impacts[k + 1] = dict(lead=None if j is None else 1000 * (at - times[j]),
                              peak=shift[before].max(), changes=int((times[changed] < at).sum()),
                              delta={key: 1000 * (a[key] - b[key])
                                     for key in ('time', 'rise', 'speed', 'radius')})
    return dict(exact=exact, same_prep=same, first=None if j is None else times[j],
                first_rates=None if j is None else rates[:, j], changes=len(changed),
                peak=shift.max(), impacts=impacts)


def report(rows):
    out = {}
    for role in MODES:
        buckets = {k: [] for k in ('all', 'early', 'before2', 'early2', 'early3')}
        for r in rows:
            points = r['replay'][role]
            hits_ = r['result'][role]['contacts']
            buckets['all'].extend(points)
            buckets['early'].extend([p for p in points if p['error'] is not None][:5])
            if len(hits_) >= 2:
                t = hits_[1]['time']
                buckets['before2'].extend(p for p in points if p['time'] < t)
                buckets['early2'].extend(p for p in points if p['time'] <= t - .1 + 1.e-10)
                if len(hits_) >= 3:
                    buckets['early3'].extend(p for p in points if t < p['time'] <= hits_[2]['time'] - .1 + 1.e-10)
        part = {}
        for tag, data in buckets.items():
            if not data:
                continue
            err = [p['error'] for p in data if p['error'] is not None]
            group = {}
            for k in TESTS:
                diffs = np.stack([p['delta'][k] for p in data])
                take = diffs > 1.e-8
                final = take[:, -1]
                group[k] = dict(changes=take.sum(axis=(0, 2)), writes=final.any(axis=1).sum(),
                                peak=diffs[:, -1].max(), axes=final.sum(axis=0),
                                size=diffs[:, -1][final].mean() if final.any() else None)
            part[tag] = dict(reads=len(data), forecasts=len(err), tests=group,
                             error=np.mean(err, axis=(0, 2)) if err else None)
        out[role] = part
    return out


def main(dest=ROOT / 'results.json.gz'):
    if dest.exists():
        raise FileExistsError(dest)
    names = ('gap_transfer.py', 'camera_brake.cjs', 'stopping_play.cjs', 'renew_motion.cjs',
             'next_flight.cjs', 'lift_choice.cjs', 'position_response.cjs')
    paths = [Path(__file__), Path(cross_axis.__file__), ROOT / 'PROTOCOL.md', ACTOR, FOLLOW, ARM,
             *(Path(__file__).with_name(n) for n in names)]
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    assert digest(ROOT / 'PROTOCOL.md') == LOCK
    prior = json.loads(ARM.read_bytes())['broad']
    policy = json.loads(ACTOR.read_bytes())
    assert policy['motor']['one'] == policy['motor']['pair']
    weights = tuple(np.asarray(w) for w in (policy['motor']['one'],
                    json.loads(FOLLOW.read_bytes())['w'], policy['transition']))
    rows = []
    for g in range(4):
        streams, decisions = {}, {}
        for role in MODES:
            p = SRC / f'{role}-{g}.json.gz'
            cost = SRC / f'cost-{role}-{g}.json'
            assert json.loads(cost.read_bytes())['pins'][str(p)] == digest(p)
            paths.extend([p, cost])
            streams[role] = json.loads(gzip.decompress(p.read_bytes()))
            decisions[role] = replay(streams[role], role, prior, weights)
        for j, trio in enumerate(zip(*streams.values(), strict=True)):
            assert len(set(r['seed'] for r in trio)) == 1
            rows.append(dict(group=g, seed=trio[0]['seed'], offer=trio[0]['offer'],
                             replay={k: decisions[k][j] for k in MODES},
                             result={k: contact_data(r) for k, r in zip(MODES, trio, strict=True)},
                             matched={k: comparisons(trio[a], trio[b]) for k, (a, b) in TESTS.items()
                                      if k != 'range'}))
    assert len(rows) == 28
    stats = report(rows)
    obj = dict(pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths},
               stages=STAGES, modes=MODES, rows=rows, stats=stats, cpu=process_time())
    with dest.open('xb') as f:
        f.write(gzip.compress(json.dumps(obj, default=lambda x: x.tolist(),
                                         allow_nan=False).encode(), mtime=0))
    print(stats['carry'], process_time())


if __name__ == '__main__':
    main()
