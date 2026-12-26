"""CL1643. Passive transfer between wrist and side image coordinates."""
from itertools import groupby

import numpy as np

UNIT = np.r_[1., np.zeros(8)]
SPECS = ('carry', 'frozen', 'reset', 'cold', 'cold_reset', 'optics', 'pixels', 'unaligned', 'familiar')


class Memory:
    """Ridge moments of relative optical measurements."""
    def __init__(self, prior=UNIT):
        self.gram = 8. * np.eye(len(UNIT))
        self.rhs = 8. * prior.copy()
        self.count = 0

    def fit(self):
        return np.linalg.solve(self.gram, self.rhs)

    def learn(self, x, y):
        self.gram += np.outer(x, x)
        self.rhs += x * y
        self.count += 1


def median_ball(balls):
    pts = [b for b in balls if b is not None]
    if len(pts) < 4:
        raise ValueError("Insufficient pause marks")
    center = np.median(pts, axis=0)
    if not np.all(np.isfinite(center)) or center[2] <= 0:
        raise ValueError("Invalid calibration")
    return center


def coordinates(side, wrist, ball, previous, dt, skew, arm, variant):
    """Current frame only. A positive vertical displacement is down on the image."""
    scale = side[2] if variant == 'pixels' else wrist[2]
    delta = (np.asarray(ball) - previous) / scale
    ratio = 0. if variant == 'unaligned' else np.clip(skew / dt, -1., 1.)
    dx, y, dr = (np.asarray(ball) - wrist) / scale + ratio * delta
    return np.r_[y, y * y / 10., dx, 5. * dr, delta[1], ratio * delta[1], arm]


def views(record):
    """Discard all fields except public, timestamped evidence."""
    reads = {t['obs']['now']: t for t in record['trace']}
    output = []
    for d in record['detections'][:36]:
        gate = d['gate']
        stamp, now = gate['stamp'], gate['read']
        t = reads[now]
        assert stamp <= now
        w = d['wrist']
        if w is not None:
            assert w in t['obs']['hand'] and w['stamp'] <= now
        output.append((stamp, now, d['ball'], w, t['encoder']))
    return output


def examples(data):
    """Construct forecasts and eligible lessons. Do not use another label from this read."""
    assert all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(data, data[1:]))
    pause = data[:12]
    side = median_ball(r[2] for r in pause)
    seen = {w['stamp']: w['ball'] for _, _, _, w, _ in pause if w and w['ball']}
    wrist = median_ball(seen.values())
    arm = np.median([r[-1] for r in pause], axis=0)
    marks = []
    rows = []
    assert pause[-1][1] <= data[12][1]
    for read, batch in groupby(data[12:], key=lambda a: a[1]):
        updates = []
        for stamp, _, target, w, enc in batch:
            valid = w and w['ball'] and 0 <= read - w['stamp'] <= .050 and abs(stamp - w['stamp']) <= .040
            if not valid:
                continue
            t = w['stamp']
            reused = t in seen
            if reused:
                assert seen[t] == w['ball']
            older = [a for a in seen if a < t]
            seen[t] = w['ball']
            if not older:
                continue
            last = max(older)
            f = {v: coordinates(side, wrist, w['ball'], np.asarray(seen[last]), t - last,
                                stamp - t, enc - arm, v)
                 for v in ('carry', 'pixels', 'unaligned')}
            fresh = not reused
            if marks:
                anchor, _, base, phi = marks[-1]
                assert anchor < stamp and marks[-1][1] < read
                velocity = 0.
                if len(marks) > 1:
                    before, _, y, _ = marks[-2]
                    velocity = (base - y) * (stamp - anchor) / (anchor - before)
                rows.append(dict(stamp=stamp, read=read, hand=t, prior=last, anchor=anchor,
                                 anchor_read=marks[-1][1], base=base, velocity=velocity,
                                 radius=side[2], reused=reused, learn=fresh and target is not None,
                                 label=None if target is None else (target[1] - base) / side[2],
                                 x={k: f[k] - phi[k] for k in f}))
            if target is not None and fresh:
                updates.append((stamp, read, target[1], f))
        marks.extend(updates)
    return dict(side=side, wrist=wrist, arm=arm, end=pause[-1][1], rows=rows)


def features(row, mode):
    key = mode if mode in ('pixels', 'unaligned') else 'carry'
    x = row['x'][key].copy()
    if mode == 'optics':
        x[-3:] = 0.
    return x


def prior(bank, excluded, mode):
    mem = Memory()
    for i, group in enumerate(bank):
        if i == excluded and mode != 'familiar':
            continue
        for item in group:
            for row in item['rows']:
                if row['learn']:
                    mem.learn(features(row, mode), row['label'])
    return mem


def issue(data, models):
    """Finish predicting the entire host batch before even reading the labels."""
    out = []
    for _, batch in groupby(data['rows'], key=lambda r: r['read']):
        rows = list(batch)
        for r in rows:
            scores = {m: float(r['base'] + r['radius'] * (mem.fit() @ features(r, m)))
                      for m, mem in models.items()}
            scores.update(last=r['base'], velocity=r['base'] + r['velocity'],
                          unit=r['base'] + r['radius'] * r['x']['carry'][0])
            out.append(dict(**{k: r[k] for k in ('stamp', 'read', 'anchor', 'anchor_read', 'base',
                                                'radius', 'hand', 'prior', 'reused', 'learn')},
                            absent=r['label'] is None, counts={m: a.count for m, a in models.items()},
                            predictions=scores))
        for r in rows:
            if r['learn']:
                assert not r['reused'] and r['label'] is not None
                for m, mem in models.items():
                    if m != 'frozen':
                        mem.learn(features(r, m), r['label'])
    return out


def history(practice, setup, records):
    basis = {m: prior(practice, setup, m) for m in ('carry', 'optics', 'pixels', 'unaligned', 'familiar')}
    def initial(mode):
        if mode in ('cold', 'cold_reset'):
            return Memory()
        return Memory(basis.get(mode, basis['carry']).fit())

    models = {m: initial(m) for m in SPECS}
    readings = []
    for r in records:
        for m in ('reset', 'cold_reset'):
            models[m] = initial(m)
        item = examples(views(r))
        rows = issue(item, models)
        readings.append(dict(seed=r['seed'], side=item['side'], wrist=item['wrist'],
                             end=item['end'], rows=rows))
    return dict(priors={m: dict(w=p.fit(), count=p.count) for m, p in basis.items()}, offers=readings)
