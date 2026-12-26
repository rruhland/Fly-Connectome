"""CL1610. Closed encoder feedback and interrupted histories, fixed optical inputs."""
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import ready_drive as job
from .ready_drive import prep, estimator, fit, law, fork, brake, src, ref, ROOT
from .response_revisit import STEP, audit, prev, exchange

MODES = ('ready', 'joint', 'local', 'fixed', 'exchange', 'latest', 'pooled', 'delay')
REFERENCE = 'prior'


class Player:
    """No knowledge of assignments, activation number, or grading rules."""
    def __init__(self, mode, prior):
        self.mode = mode
        self.prior = prior
        self.table = estimator.Response(prior).value()
        self.model = estimator.Response(prior)
        self.last = None

    def prepare(self, commands, encoders):
        if self.mode != 'pooled':
            self.model = estimator.Response(self.prior)
        if self.mode in ('local', 'fixed', 'latest'):
            self.snapshot = self.table
        else:
            self.snapshot = self.model.follow(commands, encoders)
            if self.mode == 'exchange':
                self.snapshot = self.snapshot[[1, 0, 2]]
        self.index = 0

    def read(self, previous, encoder):
        if self.index:
            self.model.observe(previous, encoder)
        else:
            self.model.begin(previous, encoder)
        self.index += 1
        if self.mode in ('joint', 'local', 'pooled'):
            return self.model.value()
        if self.mode == 'latest':
            return self.model.value() if self.last is None else self.last
        if self.mode == 'delay' and self.index <= 6:
            return self.table
        return self.snapshot

    def finish(self):
        if self.index and self.mode == 'latest':
            self.last = self.model.value()


def issue(player, u0, q0, e, z, w, p):
    start, end = e['r']['start'], e['stop']
    a = e['tape'].copy()
    origin = e['origin']
    player.prepare(u0, q0)
    bodies = []
    if start is not None:
        u = v = np.zeros(3)
        for i in range(start, len(a)):
            # Encoder observed before this decision. No post-write measurement.
            q = np.floor(audit.archive.measured(p, a[:i])[-1, 1:4]/STEP+.5)
            body = player.read(a[i-1, 1:4], q)
            if i >= end:
                v = np.zeros(3)
            else:
                t = z['trace'][16+i]
                d = prev.command(t, w, u, v, origin, body)
                assert abs(d-v).max() <= (7 if t['choice']['period'] is None else 4)
                u, v = u+d, d
                bodies.append(body.tolist())
            a[i, 1:4] = origin+u
        assert np.all(a[end:] == a[end-1])
        assert abs(a[:, 1:4]-origin).max() <= 34 and abs(a).max() <= 34
        assert abs(np.diff(a, axis=0)).max() <= 8
    player.finish()
    return a, bodies


def record(data, hits, p, a, e, body):
    start, end = e['r']['start'], e['stop']
    info = None
    if start is not None:
        info = audit.motion(p, a, start, end)
        info['hold_change'] = int(abs(a[end-1, 1:4]-a[end-2, 1:4]).max())
    return dict(hits=int(hits), motion=info, contacts=data[data[:, 3] > 0, :5].tolist(),
                commands=a[:, 1:4].astype(int).tolist(), body=body)


def stream(sim, history, copies, layout, stress, prior, w, reference):
    players = {k:Player(k, prior) for k in MODES}
    for j, ((e, z), (u, q, _)) in enumerate(zip(history, copies, strict=True)):
        r = e['r']
        arm = layout[j//2]
        p = exchange(r['params']) if arm else np.array(r['params'], float)
        if stress is not None:
            p[106] = stress
        runs = [issue(b, u, q[arm], e, z, w, p) for b in players.values()]
        a = np.stack([t for t, _ in runs])
        assert (a[:, :, ::4] == e['tape'][:, ::4]).all()
        if not j:
            np.testing.assert_array_equal(a[1], a[6])
            np.testing.assert_array_equal(a[2], a[5])
        y = sim(p, a, law.calibration(e['panel'], p[109], 2., 0.))
        hits = fit.prev.count(y, e['deadline'])
        out = {m:record(y[i], hits[i], p, a[i], e, runs[i][1]) for i, m in enumerate(MODES)}
        if stress is None:
            base = reference[e['panel'], layout, z['seed']]['table']['latest']
            out[REFERENCE] = {k:base[k] for k in ('motion', 'hits', 'contacts', 'commands')}
        yield dict(seed=z['seed'], group=r['group'], panel=e['panel'], offer=j, arm=arm, layout=layout,
                   stress=stress, sign=int(p[106]), start=r['start'], stop=e['stop'], table=out)


def summarize(rows, mode, stresses=None):
    cells = [r['table'][mode] for r in rows]
    hits = np.array([x['hits'] for x in cells])
    diff = np.array([r['table']['ready']['hits'] for r in rows])-hits
    data = dict(offers=len(rows), active=sum(r['start'] is not None for r in rows),
                total=int(hits.sum()), median=float(np.median(hits)),
                attempts=[sum(c['hits'] for r, c in zip(rows, cells) if r['offer']==k) for k in range(6)],
                by_law=[sum(c['hits'] for r, c in zip(rows, cells) if r['panel']==law_name)
                        for law_name in ('constant', 'both')],
                by_order={''.join(map(str, order)):sum(c['hits'] for r, c in zip(rows, cells)
                          if r['layout']==order) for order in sorted(set(r['layout'] for r in rows))},
                reached=[int((hits >= i).sum()) for i in (1, 2, 3, 4, 8)],
                gain=int(np.maximum(diff, 0).sum()), loss=int(np.maximum(-diff, 0).sum()),
                omit=[int(sum(d for r, d in zip(rows, diff) if r['group']!=g)) for g in range(4)])
    active = [x['motion'] for x in cells if x['motion']]
    for name in ('issued', 'measured'):
        values = [x[name] for x in active]
        data[name] = dict(rapid=sum(x['rapid'] for x in values),
            speed=float(np.median([x['speed'] for x in values])),
            jerk=float(np.median([x['jerk_per_speed'] for x in values])))
    data['tail'] = max(x['hold_deg'] for x in active)
    if mode != REFERENCE:
        data['hold_changes_gt4'] = sum(x['hold_change']>4 for x in active)
    if stresses is not None and mode != REFERENCE:
        signs = []
        for sign in fit.SIGNS:
            extra = [r for r in stresses if r['stress']==sign]
            for a, b in zip(rows, extra, strict=True):
                for col in ('seed', 'layout', 'panel'):
                    assert a[col] == b[col]
            signs.append([x['table'][mode]['hits'] for x in extra])
        data['signs'] = np.sum(signs, axis=1).tolist()
        data['floor'] = int(np.min(signs, axis=0).sum())
    return data


def main():
    fit_path, old_path = ROOT/'fit.json', prep.prior.ROOT/'results.json.gz'
    model = json.loads(fit_path.read_bytes())
    old = json.loads(gzip.decompress(old_path.read_bytes()))
    files = []
    for base in (model, old):
        paths = [Path(k) for k in base['pins'] if ':' not in k]
        assert all(base['pins'][k]==v for k,v in src.pins(paths).items())
        files.extend(paths)
    files += [fit_path, old_path, Path(__file__), Path(job.__file__), Path(prep.prior.__file__)]
    previous = {(r['panel'], tuple(r['layout']), r['seed']):r for r in old['rows']}
    prior = brake.response.Profile().model.w.copy()
    w = np.array(model['model']['w'])
    nominal, stresses = [], []
    with law.runtime(fork) as sim:
        for panel, history in prep.mem.dataset(files):
            copies = [prep.preparation(e, z) for e, z in history]
            for e, z in history:
                fit.fit.check(sim, e)
            for layout in product((0, 1), repeat=3):
                nominal.extend(stream(sim, history, copies, layout, None, prior, w, previous))
                if layout in prep.mem.ARMS:
                    for sign in fit.SIGNS:
                        stresses.extend(stream(sim, history, copies, layout, sign, prior, w, previous))
            print(panel, nominal[-1]['group'], ref.job.cpu(), flush=True)
    primary = [r for r in nominal if r['layout'] in prep.mem.ARMS]
    assert (len(primary), len(nominal), len(stresses)) == (96, 384, 288)
    stats = {panel:{m:summarize(roster, m, signs) for m in (*MODES, REFERENCE)}
             for panel, roster, signs in [('primary', primary, stresses), ('all', nominal, None)]}
    for m, record in stats['primary'].items():
        print(m, record['total'], record['reached'], record.get('signs'), record.get('floor'))
    with (ROOT/'results.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(dict(rows=nominal, stresses=stresses, stats=stats,
                     pins=src.pins(files), cpu=ref.job.cpu()), allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
