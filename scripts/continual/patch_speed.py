"""CL1739. Fit a causal rate correction for lift away from the contact point."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1739_patch_speed")
LEVER = np.array([.282784, .309566, .237982])
AXIS = (LEVER - LEVER.mean()) / np.ptp(LEVER) * 2
RADIUS = .050
MODES = ("prior", "point", "disk", "erase", "reverse", "reset", "fixed")


def stage(frames):
    """The first revision updates the optical ratio. No future marks."""
    return np.array([0 if f["choice"]["ratio"] == .55 else
                     1 + int(f["choice"]["ratio"] > .71) for f in frames], int)


def rates(x, branch, w):
    """Pack gains for CL1608. Its live encoder loop evaluates the three terms."""
    if w.shape[1:] != (3, 3, 2) or len(branch) != len(x):
        raise ValueError("Expected stage, feature, common and lever gains")
    a = np.broadcast_to(x, (len(w), *x.shape)).copy()
    gains = w[..., :1] + w[..., 1:] * AXIS
    for i, col in enumerate((3, 5, 8)):
        # Online response deviation, prior issued rate and latest measured rate.
        a[:, :, col::11] += gains[:, branch, i]
    return a


def controls(point, disk):
    w = np.stack([np.zeros_like(disk), point, disk, disk, disk, disk, disk])
    w[3, :, 0] = 0
    w[4, :, 0] *= -1
    return w


def instrument(code):
    """Two grading slots only. Do not alter collision detection or impulse."""
    old = "hit[5]=-approach; hit[6]=apparent;"
    new = """
        V dn=n-n0;
        V tangent=dn-n*(dot(n,dn)/dot(n,n));
        V normal=rel-off;
        hit[5]=(dot(next-face,n)-dot(normal,dn))/dt;
        hit[6]=hit[5]-RADIUS*std::sqrt(dot(tangent,tangent))/dt;
    """
    assert code.count(old) == 1
    return code.replace(old, new.replace("RADIUS", str(RADIUS)))


@contextmanager
def runtime(job):
    # The controller binary and all native physical effects are unchanged.
    with (patch.object(job.fit.law, "source", return_value=instrument(job.motor.source())),
          job.run.runtime() as play, job.fit.law.runtime(job.fit.fork) as sim):
        yield play, sim


def consecutive(h, end, mm=45, disk=False):
    b = h[:, 1:]
    active = (b[..., 3] > 0) & (b[..., 3] < end)
    ok = active & (b[..., 0] > .05) & (b[..., 1] >= mm / 1000)
    if disk:
        ok &= b[..., 6] > .05
    return np.cumprod(ok, axis=1).sum(1)


def objective(h, end, disk):
    n, high = consecutive(h, end), consecutive(h, end, 50)
    z = h[:, 1:4]
    speed, rise, radius, time = np.moveaxis(z[..., :4], -1, 0)
    # Control differs only in which measured speed earns extra credit.
    valid = (time > 0) & (time < end)
    lift = z[..., 6] if disk else speed
    reserve = np.clip((lift - .05) / .06, -1., 1.)
    quality = np.clip(np.minimum((speed - .05) / .075, (rise - .045) / .018), -1., 1.)
    room = np.clip((.076 - radius) / .035, -1., 1.)
    q = np.where(valid, .38*quality + .18*room + .65*reserve, -1.2)
    return (1.35*n + .90*high + 1.25*(n > 0) + .50*(n >= 2)
            + (q * (n[:, None] >= np.arange(3))).sum(1))


def evaluate(job, play, sim, batch, w, disk):
    benefits, ordinary, protected = [], [], []
    eligible = np.ones(len(w), dtype=bool)
    for history in batch:
        bank = job.run.start(len(w))
        for e, p, x, branch in history:
            u, q = play(p, e, rates(x, branch, w), bank)
            # A CL1684 history ends while active. Reject an over-fast final
            # write even there. The actor cannot see the end of the tape.
            stop = e["stop"]
            ok = abs(u[:, stop-1] - u[:, stop-2]).max(axis=1) <= 4
            eligible &= ok
            assert eligible[0]
            job.motor.check_commands(e, u[ok])
            hits = [sim(job.timing.desynchronize(p, k), u, e["setup"]) for k in (0, -6, 6)]
            end = e["deadline"]
            v = np.stack([objective(h, end, disk) for h in hits])
            delta = v - v[:, :1]
            gain = delta + .6*np.minimum(delta, 0)
            cost = job.motion.motion(e, q, u)[0]
            value = .25*gain[0] + .4*gain.mean(0) + .35*(v.min(0)-v[:, 0].min()) - .8*cost
            benefits.append(value - value[0])
            ordinary.append(consecutive(hits[0], end))
            protected.append(consecutive(hits[0], end, disk=True))
    return (np.where(eligible, np.mean(benefits, axis=0) - .005*np.mean(w*w, axis=(1, 2, 3)), -1e6),
            np.stack(ordinary), np.stack(protected))


def learn(job, play, sim, batch, mode):
    rng = np.random.default_rng(173900)
    zero = best = mean = np.zeros((3, 3, 2))
    std = np.full_like(zero, 1.35)
    log = []
    for j in range(14):
        diff = rng.normal(size=(22, *mean.shape))*std
        w = np.concatenate(([zero, best, mean], mean+diff, mean-diff)).clip(-5., 5.)
        v, h, p = evaluate(job, play, sim, batch, w, mode == "disk")
        assert v[0] == 0 and np.isfinite(v).all()
        elite = np.argsort(-v, kind="stable")[:7]
        ix = elite[0]
        best = w[ix].copy()
        mean = .22*mean + .78*w[elite].mean(0)
        std = np.maximum(.1, .4*std + .6*w[elite].std(0))
        log.append(dict(rejected=int((v == -1e6).sum()), value=float(v[ix]), gains=best.tolist(),
                        nominal=h.sum(0)[[0, ix]].tolist(), disk=p.sum(0)[[0, ix]].tolist(),
                        lost=int(np.maximum(0, h[:, 0]-h[:, ix]).sum())))
        print(mode, j, v[ix], log[-1]["nominal"], log[-1]["disk"], job.ref.job.cpu(), flush=True)
    return dict(w=best.tolist(), log=log)


def practice():
    from . import local_timing as job
    files = [*job.sources(), ROOT/"PROTOCOL.md", Path(__file__),
             Path(__file__).with_name("ready_allocation.cjs")]
    batch = [[(e, p, x, stage(e["frames"])) for e, p, x, _, _ in hist if len(x)]
             for _, _, hist in job.base.episodes(files, False)]
    with runtime(job) as (play, sim):
        fits = {mode: learn(job, play, sim, batch, mode) for mode in ("point", "disk")}
    with (ROOT/"fit.json").open("x") as out:
        json.dump(dict(fits=fits, pins=job.src.pins(files), cpu=job.ref.job.cpu(),
                       active=sum(map(len, batch))), out, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    practice()
