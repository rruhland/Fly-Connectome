"""CL915. Estimated simultaneous motion capacity at different waiting postures."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import free_intercept as fit, posture_access as static
from .stroke_replication import PRACTICE, train, digest
from .free_intercept_trials import engine, load, worker

ROOT = Path('artifacts/cl915_mount_clearance')
POSTURES = Path('artifacts/cl604_ready_set/results.json')


def screen(q):
    return (q['radial'] <= .055 and abs(q['axial']) <= .006 and q['error'] <= .65
            and q['excess'] < .01 and q['sink'] == 0. and q['forward'] >= .05)


def prelude(g, index):
    r = g['requests'][index]
    obs = [o for p in g['points'] for o in p['obs']]
    t = r['tick']
    paid = max(i for i in range(t+1) if obs[i][0])
    first = next(i for i in range(paid, t+1) if obs[i][1] is not None and obs[i][1][4] < -.85)
    return np.array(r['choice']['f']), np.array(obs[t][3]), min(12, t-first)


def solve(arm, shift, origin, cap, limits, forecast, lead, fixture):
    f = forecast.copy()
    f[2] += lead/60.
    # A two-sided blade can deflect an incoming ball using either face.
    class Both:
        def pose(self, q):
            p = arm.pose(q)
            p[p[:, 4] > 0, 3:] *= -1.
            return p

    def errors(z):
        r = fit.residual(z, Both(), shift, origin, cap, f, limits)
        x = fit.target(f, z)[0]
        return np.column_stack((r, np.maximum(x[:, 1]+1.37, 0.)/.002,
                                np.maximum(fixture+.05-x[:, 1], 0.)/.008))

    rng = np.random.default_rng(915)
    z = rng.uniform(-.85, .85, (24, 12))
    z[:, 0] = np.repeat([-.98, -.56, .56, .98], 6)
    z[:, 4] = np.tile([-.98, .98, -.55, .55, -.21, .21], 4)
    z[:, 1:3] = np.clip(z[:, 1:3], -.99, .99)
    z[::2, 10] = -.45
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(z.shape[1])
    for _ in range(24):
        e = errors(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, z.shape[1])
        j = (errors(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (errors(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    residual = errors(z)
    x, _, _ = fit.target(f, z)
    t, q, _, _ = fit.endpoints(z, origin, cap, 60*f[2])
    poses = arm.pose(q)
    rows = []
    for i, e in enumerate(residual):
        row = dict(axial=float(e[0]*.003), radial=float(np.linalg.norm(e[1:4])*.037),
                   error=float(np.linalg.norm(e[4:7])*.37), excess=float(abs(e[7:17]).max()*.006),
                   sink=float(static.sink(poses[i, :3]+shift, poses[i, 3:])),
                   forward=float(x[i, 1]-fixture), depth=float(x[i, 1]), q=q[i].tolist(),
                   clock=float(t[i, 0]), cost=float(e@e), parameters=z[i].tolist())
        row['ok'] = screen(row) and row['depth'] <= -1.369
        rows.append(row)
    return min(rows, key=lambda r: (not r['ok'], r['cost']))


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', body.MODEL, engine.motor.BANK, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (body, engine, fit, static, static.warning))
    arm, shift = body.Arm(), engine.load_shift()
    data = load(PRACTICE, files)['games']
    cap = fit.speeds(load(fit.PRACTICE, files)['games'])
    limits = engine.motor.Motor(False).limits[:, :5]
    a = load(POSTURES, files)
    terminal = []
    selected = []
    for i, g in enumerate(data):
        p = g['points'][-1]
        e = [v for v in p['events'] if v['kind'] == 'fixture_contact']
        j = g['returns']
        contact = p['placements']['delivered'][-1]['near_contact'] is not None
        terminal.append(dict(game=i, shot=j, reason=p['terminal']['reason'], contact=contact, events=e))
        if e:
            assert len(e) == 1 and e[0]['collider'] == 'tt29_camera_foot' and j >= 2
            selected.extend([(i, j, e[0]['ball'][1]), (i, j-1, -5.)])
    assert len(selected) == 14
    rows = []

    def evaluate(i, j, y, variants):
        f, old, lead = prelude(data[i], j)
        poses = dict(usual=old, mixed=np.array(a['frozen']), low=np.array(a['low']))
        options = {k: solve(arm, shift, poses[k.split('_')[0]], cap, limits, f,
                            lead if k.endswith('_early') else 0, y) for k in variants}
        rows.append(dict(game=i, shot=j, forecast=f.tolist(), lead=lead, fixture=y > -5., options=options))

    keys = [p+s for p in ('usual', 'mixed', 'low') for s in ('', '_early')]
    for i, j, y in selected:
        evaluate(i, j, y, keys)
    counts = {k: [sum(int(r['options'][k]['ok']) for r in rows if r['fixture'] == b)
                  for b in (True, False)] for k in keys}
    print(counts, flush=True)
    keep = [k for k, (x, y) in counts.items() if x >= 4 and y >= 6]
    expanded = {}
    if keep:
        compare = sorted(set(keep+['usual', 'usual_early']))
        for i, g in enumerate(data):
            for j in range(1, g['returns']):
                if (i, j, -5.) not in selected:
                    evaluate(i, j, -5., compare)
        for k in compare:
            wins = [r['options'] for r in rows if not r['fixture']]
            ref = 'usual_early' if k.endswith('_early') else 'usual'
            expanded[k] = dict(n=len(wins), ok=sum(int(w[k]['ok']) for w in wins),
                               displaced=sum(int(w[ref]['ok'] and not w[k]['ok']) for w in wins))
    print(expanded)
    worker._write(ROOT/'results.json', dict(terminal=terminal, rows=rows, counts=counts, expanded=expanded,
        cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
