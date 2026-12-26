"""CL1527. Assisted practice and conditional development screen, offline only."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arrival_skill as actor, flight_balance as ref, paired_lift as audit
from . import paired_lift_prefix as prefixes, response_preload_feedback as screen

ROOT = Path('artifacts/cl1527_arrival_skill')
ROLES = ('base', 'online', 'frozen', 'exchanged', 'current')
STRESS = (0, -1, 1)
STEP = 360/4096


def examples(files, evaluate=False):
    base = json.loads(ref.BASE.read_text())
    follow = json.loads(ref.FOLLOW.read_text())['w']
    panels = ({'CL1519': json.loads(screen.PREFIX.read_text())} if evaluate else
              json.loads(prefixes.PREFIX.read_text())['panels'])
    for panel, data in panels.items():
        for group in range(4):
            path = (screen.job.path(group, 'base') if evaluate else
                    ROOT.parent/f'{panel.lower()}_release_learning'/f'online-{group}.json.gz')
            files.append(path)
            live = json.loads(gzip.decompress(path.read_bytes()))[:-1]
            rows = [r for r in data['rows'] if r['group'] == group]
            memory = actor.Memory()
            for r, z in zip(rows, live, strict=True):
                assert r['seed'] == z['seed'] and r['offer'] == z['offer']
                tr = z['trace'][16:]
                u = np.asarray([t['issued'][1:4] for t in tr])/STEP
                enc = np.asarray([t['encoder'] for t in tr])/STEP
                cue = next(i for i, t in enumerate(tr) if t['choice'] and
                           t['effect']['n'] == 1 and t['effect']['request'])
                assert r['start'] < cue < r['stop']
                history = (u[:cue], enc[:cue+1])
                taps = memory.observe(*history)
                models = np.stack([actor.PRIOR, taps, actor.PRIOR,
                                   taps[[1, 0, 2]], actor.Memory().observe(*history)])
                x, y = actor.design(u[:cue+2], enc[:cue+3])
                error = np.einsum('bai,tai->bta', models, x[-2:])-y[None, -2:]
                o = np.asarray(z['prefix']['origin'][1:4])/STEP
                origin = u[0]
                np.testing.assert_array_equal(origin, o)
                np.testing.assert_array_equal(u, np.asarray(r['commands'][0])[:, 1:4])
                steps = []
                for t in tr[cue:r['stop']]:
                    spec = ref.prepare(t, z['local_body'], base, follow)
                    h = t['choice']['originalH']
                    steps.append((spec, h, actor.activation(h, origin, models)))
                yield dict(panel=panel, r=r, cue=cue, origin=origin, steps=steps, taps=taps,
                           error=error, ratio=tr[cue]['choice']['ratio'])


def controls(ex, weights, roles):
    r, o = ex['r'], ex['origin']
    command = np.array(r['commands'][0])
    out = np.broadcast_to(command, (len(weights), *command.shape)).astype(float, copy=True)
    cut = ex['cue']
    u = out[:, cut-1, 1:4]-o
    v = out[:, cut-1, 1:4]-out[:, cut-2, 1:4]
    lo, hi = np.maximum(-34, -34-o), np.minimum(34, 34-o)
    for j, (spec, h, basis) in enumerate(ex['steps'], cut):
        if ex['ratio'] < actor.LIMIT and h >= -7.5:
            state = (basis[0][roles], basis[1][roles])
            request = actor.policy(weights, state, u, v)
            delta = actor.limit(request, v, spec[-1])
            if np.any(roles == 0):
                delta = np.where((roles == 0)[:, None], ref.advance(spec, u, v, 0.), delta)
        else:
            delta = ref.advance(spec, u, v, 0.)
        y = np.clip(u+delta, lo, hi)
        out[:, j, 1:4] = y+o
        v, u = y-u, y
    out[:, r['stop']:, 1:4] = (u+o)[:, None, :]
    return out


def initialize(practice):
    """Project practiced rates onto the new controller as a warm start."""
    x, y = [], []
    for ex in practice:
        o, cut = ex['origin'], ex['cue']
        u = np.array(ex['r']['commands'][0])[:, 1:4]-o
        v = np.diff(u, axis=0, prepend=u[:1])
        for i, (_, h, (w, a)) in enumerate(ex['steps'], cut):
            if h >= -7.5:
                ctx = np.column_stack([a[1], u[i-1]/24, v[i-1]/8])
                x.extend((w[1, :, :, None]*ctx[:, None, :]).reshape(3, -1))
                y.extend(v[i])
    x, y = np.array(x), np.array(y)
    return np.linalg.solve(x.T@x+np.eye(actor.WIDTH)*2., x.T@y)


def play(sim, r, commands):
    outputs = []
    for spin in STRESS:
        p = np.array(r['params'])
        p[-4] += spin
        outputs.append(sim(p, commands))
    return np.stack(outputs)


def powered(flights, deadline, rise=.045):
    v, h, _, t, _ = np.moveaxis(flights[..., 1:, :], -1, 0)
    return np.cumprod((v > .05) & (h >= rise) & (t < deadline), axis=-1).sum(-1)


def value(ex, u, flights):
    r = ex['r']
    deadline = (r['params'][107]+r['stop'])/30
    n = powered(flights, deadline)
    v, h, d, t, _ = np.moveaxis(flights[:, :, 1:3], -1, 0)
    margin = (t > 0)*(.3 + np.clip((h-.045)/.035, -.8, 1) +
                     .25*np.clip(v/.20, -1, 1) - .5*(d/.076)**2)
    # Reward third strike only through a powered second.
    reward = (3.2*(n > 0) + 3.4*(n > 1) + (n > 2) + .5*margin[..., 0]
              + (n > 0)*margin[..., 1])
    pitch = u[:, ex['cue']-2:r['stop']+1, 1:4]
    accel = np.diff(pitch, n=2, axis=1)
    turns = np.maximum(0., abs(accel)-4)
    cost = .021*np.mean(accel**2, axis=(1, 2)) + .008*turns.sum((1, 2))
    return .65*reward.mean(0)+.35*reward.min(0)-cost, n[0]


def train(rows, sim):
    batch = 80
    rng = np.random.default_rng(1527)
    practice = [ex for ex in rows if ex['ratio'] < actor.LIMIT]
    center = best = initialize(practice)
    spread = np.tile([4., 2., 2., 2., 2., 2.], len(actor.CENTERS))
    online = np.ones(batch, dtype=int)
    progress = []
    for i in range(60):
        w = center + rng.normal(size=(batch, actor.WIDTH))*spread
        w[0], w[1] = best, center
        results = []
        for ex in practice:
            u = controls(ex, w, online)
            results.append(value(ex, u, play(sim, ex['r'], u)))
        reward = np.mean([v for v, _ in results], axis=0)
        hits = np.stack([n for _, n in results])
        keep = np.argsort(-reward, kind='stable')[:12]
        best = w[keep[0]].copy()
        elite = w[keep]
        center = .25*center+.75*elite.mean(0)
        spread = np.maximum(.20, .5*spread+.5*elite.std(0))
        runs = hits[:, keep[0]]
        progress.append([float(reward.max()), int(runs.sum()), int((runs >= 2).sum())])
        if i % 5 == 0:
            print(i, progress[-1], ref.job.cpu(), flush=True)
    return best, progress


def main():
    files = [Path(__file__), Path(actor.__file__), Path(ref.__file__), prefixes.PREFIX,
             ROOT/'PROTOCOL.md', ref.BASE, ref.FOLLOW, Path(ref.fork.__file__),
             ref.fork.CONTACT, ref.fork.sim.CPP]
    rows = list(examples(files))
    assert len(rows) == 32
    with ref.fork.runtime() as sim:
        for ex in rows:
            original = controls(ex, np.zeros((1, actor.WIDTH)), np.array([0]))[0]
            np.testing.assert_array_equal(original, ex['r']['commands'][0])
        check = ref.fork.verify(sim, [ex['r'] for ex in rows])
        w, history = train(rows, sim)
    result = dict(w=w.tolist(), progress=history, check=check, pins=prefixes.pins(files), cpu=ref.job.cpu())
    with (ROOT/'fit.json').open('x') as f:
        json.dump(result, f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
