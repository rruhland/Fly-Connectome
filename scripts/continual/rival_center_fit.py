"""CL2004. Optical practice only. Fit a rear drive allowing for finite joint travel."""
from pathlib import Path
import json

import numpy as np

from .rally_rebuild_teacher import PRACTICE, CUTS, SHIFT, read, pins, cpu

ROOT = Path("artifacts/cl2004_rival_center")
PLAN = ROOT/"FIT.md"
LOCK = "f820546edfa0a71e23965aa4fa20a18e3fa4e481ad6aab32b6e73e1ad09a702d"
BANK = ROOT/"travel.npz"
META = ROOT/"practice.json"
SPEED = np.array([.040, .027, .029, .046, .041])
START = np.array([0., -1.745, -1.69, 1.59, -.735])


def samples(games):
    high = [r["choice"]["f"] for g in games for r in g["requests"][1:]
            if r["choice"]["f"][1] > 1.12]
    # Cover both wings, including the gap near zero in the older practice set.
    rng = np.random.default_rng(2004)
    x = np.repeat(np.asarray(high), 32, axis=0)
    x += rng.normal(size=x.shape)*[.077, .045, .044, .18, .22, .31]
    x[:, 0] = rng.uniform(0., .245, size=len(x))
    x[::32] = high
    x = x[(abs(x[:, 0]) < .28) & (x[:, 1] > 1.115) & (x[:, 2] < .61)]
    return np.vstack((x, x*[-1., 1., 1., -1., 1., 1.]))


def fit(arm, shift, limits, f, steps=32):
    """Finite differences on the optical approximation. No deployment search."""
    lo, hi = limits[1:]
    scale = np.array([.80, .48, .45, .51, .78, .043, .036, .037, .070, .041,
                      4., .15, .42, .32])
    pan = -4.6*f[:, :1]
    shift0 = .44-.046*(60.*f[:, 2:3]-25.)
    q0 = np.hstack((pan, -1.12+0.*pan, -1.23+0.*pan, shift0, -.735-pan))
    v0 = np.array([0., .026, .022, -.041, 0.])
    x0 = np.column_stack((f[:, 0], np.full(len(f), -1.53), f[:, 1]))
    velocity = f[:, 3:]
    acc = [0., 0., -9.81]-.13*np.linalg.norm(velocity, axis=1, keepdims=True)*velocity

    def evaluate(w, report=False):
        def expand(a):
            return np.repeat(a, len(w)//len(f), axis=0)
        dx = w*scale
        q = expand(q0)+dx[:, :5]
        v = v0+dx[:, 5:10]
        dt = (dx[:, 10:11]+1.25)/60.
        t = (expand(f[:, 2:3])+dt)*60.
        x = expand(x0)+dt*(expand(velocity)+.5*dt*expand(acc))
        vin = expand(velocity)+dt*expand(acc)
        pre, now, post = np.split(arm.pose(np.vstack((q-v, q, q+v))), 3)
        center = now[:, :3]+shift
        normal = -now[:, 3:]
        gap = x-center
        depth = (gap*normal).sum(1, keepdims=True)
        tangent = gap-depth*normal
        rate = (post-pre)*30.
        push = (normal*rate[:, :3]+gap*rate[:, 3:]).sum(1, keepdims=True)
        out = .90*vin+normal*(1.84*push-1.77*(vin*normal).sum(1, keepdims=True))
        duration = .64+dx[:, 11:12]
        travel = -np.expm1(-.54*duration)/.54
        goal = np.hstack((dx[:, 12:13], .71+dx[:, 13:14], .78+9.81*(duration-travel)/.54))
        desired = (goal-x)/travel
        # Account for acceleration from rest and smooth exchange of velocities.
        lead = np.array([1.5, 2.5, 2., 1.5, 1.5])
        blend = np.array([4., 6., 5., 4., 4.])
        debt = np.maximum(0., abs(q-START-blend*v)-(t-lead-blend)*SPEED)
        bounds = np.hstack((q-4.*v, q+2.*v))
        excess = bounds-np.clip(bounds, np.tile(lo, 2), np.tile(hi, 2))
        drift = vin-rate[:, :3]
        slip = drift-(drift*normal).sum(1, keepdims=True)*normal

        def rim(sign):
            r = np.linalg.norm(tangent+sign*slip/120., axis=1, keepdims=True)
            return np.maximum(0., r-.056)/.007
        residual = np.hstack(((depth-.026)/.0015, tangent/.022, (out-desired)/.16,
                              debt/.011, excess/.003, np.maximum(0., abs(v)-SPEED)/.0012,
                              rim(1.), rim(-1.), np.minimum(0., normal[:, 1:2]-.75)/.017,
                              rate[:, 3:]/3., .52*w))
        if report:
            return np.hstack((q, v, dt*60., np.linalg.norm(tangent, axis=1, keepdims=True),
                              depth, push, out, desired, debt, (residual**2).sum(1, keepdims=True)))
        return residual

    w, eye = np.zeros((len(f), len(scale))), np.eye(len(scale))
    damping = np.full((len(w), 1, 1), 2.)
    for _ in range(steps):
        e = evaluate(w)
        probes = (w[:, None]+.0001*eye).reshape(-1, len(scale))
        jac = (evaluate(probes).reshape(len(w), len(scale), -1)-e[:, None])/.0001
        change = np.linalg.solve(jac@jac.transpose(0, 2, 1)+damping*eye, jac@e[:, :, None])[:, :, 0]
        trial = np.clip(w-change, -1., 1.)
        good = (evaluate(trial)**2).sum(1) < (e**2).sum(1)
        w[good] = trial[good]
        damping = np.clip(damping*np.where(good, .45, 5.)[:, None, None], .001, 1.e7)
    return evaluate(w, True)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not META.exists() and not BANK.exists() and pins([PLAN])[str(PLAN)] == LOCK
    arm = body.Arm()
    with np.load(SHIFT) as data:
        shift = data["shift"]
    keys = samples(read(PRACTICE)["games"])
    limits = np.asarray(read(CUTS)["limits"])
    codes = np.vstack([fit(arm, shift, limits, block) for block in np.array_split(keys, 12)])
    assert np.isfinite(codes).all()
    with BANK.open("xb") as stream:
        np.savez_compressed(stream, keys=keys, codes=codes[:, :11])
    sources = [PLAN, Path(__file__), body.MODEL, body.__file__, PRACTICE, CUTS, SHIFT, BANK,
               read.__code__.co_filename]
    summary = dict(n=len(keys), cpu=cpu(), pins=pins(sources),
                   percentiles=np.percentile(codes, [10, 50, 90], axis=0).tolist())
    META.write_text(json.dumps(summary, indent=2)+"\n")
    print(len(keys), np.round(summary["percentiles"], 4), cpu())


if __name__ == "__main__":
    run()
