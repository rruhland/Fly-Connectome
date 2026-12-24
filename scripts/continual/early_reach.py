"""CL925. Compare arrival time and preparation limits in a learned body model."""
from pathlib import Path
from time import process_time

import numpy as np

from . import reverse_trials as prior
from .reverse_trials import fit, teach, load, engine, worker, digest

ROOT = Path('artifacts/cl925_early_reach')
MODES = ('narrow', 'wide', 'free')


def sink(p, n):
    # Vectorized disk/table intersection from the CL337 evaluator.
    radius = teach.geometry.warning.RADIUS
    y, z = n[:, 1], n[:, 2]
    yy = np.sqrt(np.maximum(0., 1.-y*y))
    zz = np.sqrt(np.maximum(0., 1.-z*z))
    d = -1.37-p[:, 1]
    w = d/np.maximum(yy, 1.e-10)
    rim = (-w*y*z-abs(n[:, 0])*np.sqrt(np.maximum(0., radius**2-w*w)))/np.maximum(yy, 1.e-10)
    low = np.where(radius*y*z/np.maximum(zz, 1.e-10) < d, rim, -radius*zz)
    return np.where(d > radius*yy, 0., np.maximum(0., .76-p[:, 2]-low))


def solve(arm, shift, ref, cap, f, limits, mode):
    class Faces:
        def pose(self, q):
            p = arm.pose(q)
            p[p[:, 4] > 0, 3:] *= -1.
            return p

    lo, hi = limits[1:]
    clock = 60*f[2]
    narrow = mode == 'narrow'
    free = mode == 'free'

    def error(z, details=False):
        h = z.copy()
        if not narrow:
            h[:, 10] = 1.5*z[:, 10]-.5
        initial = ref
        if free:
            # Treat the pre-strike configuration as an independent variable.
            initial = lo+.5*(1.+z[:, :5])*(hi-lo)
            h[:, :5] = 0.
        t, q, _, v = fit.endpoints(h, initial, cap, clock)
        x = fit.target(f, h)[0]
        a = arm.pose(q)
        e = fit.residual(h, Faces(), shift, initial, cap, f, limits)
        depth = sink(a[:, :3]+shift, a[:, 3:])
        err = np.column_stack([e, depth/.002, np.maximum(0., .78-x[:, 2])/.003,
            np.maximum(0., 7.-t[:, 0])/.03, np.maximum(0., x[:, 1]+1.30)/.01 if narrow else np.zeros(len(z))])
        if not details:
            return err
        ok = ((abs(e[:, 0]) <= 2.) & (np.linalg.norm(e[:, 1:4], axis=1)*.037 <= .055)
              & (np.linalg.norm(e[:, 4:7], axis=1)*.37 <= .60) & (depth <= .002)
              & (abs(e[:, 7:17]).max(1)*.006 <= .005) & (x[:, 2] >= .78) & (t[:, 0] >= 7.))
        early = (t[:, 0] < clock-6.) | (x[:, 1] > -1.30)
        cost = (err**2).sum(1)
        deficit = np.maximum(0., abs(q-ref-4.*v)-(t-4.5)*cap)
        i = int(np.argmin(np.where(ok, cost, np.inf))) if ok.any() else int(cost.argmin())
        return dict(feasible=int(ok.sum()), early=int((early & ok).sum()), cost=float(cost[i]),
                    radius=float(np.linalg.norm(e[i, 1:4])*.037), exit=float(np.linalg.norm(e[i, 4:7])*.37),
                    ticks=float(t[i, 0]-clock), y=float(x[i, 1]), deficit=deficit[i].tolist())

    z = teach.seeds(f, ref, cap)
    if free:
        start = ref+(clock-4.5)*cap*z[:, :5]
        z[:, :5] = np.clip(2.*(start-lo)/(hi-lo)-1., -.99, .99)
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(12)
    for _ in range(24):
        e = error(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, 12)
        j = (error(probes).reshape(len(z), 12, -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (error(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return error(z, True)


def summarize(rows):
    def by_mode(sample):
        return {k: sum(r[k]['feasible'] > 0 for r in sample) for k in MODES}
    faults = [r for r in rows if not r['won']]
    early = [r for r in faults if r['wide']['early'] and not r['narrow']['feasible']]
    opened = [r for r in faults if r['free']['feasible'] and not r['wide']['feasible']]
    deficit = np.array([r['free']['deficit'] for r in opened]).reshape(-1, 5)
    return dict(faults=by_mode(faults), wins=by_mode([r for r in rows if r['won']]),
                early=len(early), opened=len(opened), deficit_over_05=(deficit > .05).sum(0).tolist(),
                native=len(early) >= 4, prepare=len(opened) >= 6)


def main():
    from scripts.experimental import tt1065_rotary_transfer as optical
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', optical.MODEL, engine.forecast.optics.gap.DATA,
             engine.motor.BANK}
    files.update(Path(m.__file__) for m in (fit, teach, teach.geometry, teach.geometry.warning, optical,
                                            engine, engine.motor, prior))
    arm, shift = optical.Arm(), engine.load_shift()
    limits = engine.motor.Motor(False).limits[:, :5]
    rows = []
    for slot in range(4):
        d = load(prior.ROOT/f'case-{slot}.json.gz', files)
        for r in d['rows']:
            old = r['original']
            args = (arm, shift, np.array(old['ref']), np.array(d['cap']), np.array(r['f']), limits)
            rows.append(dict(id=r['id'], leg=r['leg'], won=old['wins'][0][-1],
                             **{k: solve(*args, k) for k in MODES}))
    report = summarize(rows)
    print(report)
    worker._write(ROOT/'results.json', dict(rows=rows, report=report, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
