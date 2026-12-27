"""CL1828 follow-up. Change an achievable rate fraction, then use every old limiter."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import wrist_reversal_screen as screen
from .wrist_reversal_fit import ROOT, practice, previous
from .wrist_reversal_screen import old, pair, base, src

PLAN = ROOT/"FOLLOWUP.md"
MODEL = ROOT/"room.json"
KNOTS = (6., 4., 2., 0., -2., -4., -6.)
SIZE = (len(KNOTS), 3, 4)


def basis(frames):
    if not frames:
        return np.empty((0, len(KNOTS)))
    opening = frames[0]["opening"]
    speed = opening["rise"]/opening["ratio"]
    h = frames[0]["choice"]["originalH"]+60*.06*speed/9.81-np.arange(len(frames))
    b = np.exp(-.5*((h[:, None]-KNOTS)/1.15)**2)
    return b/np.maximum(1., b.sum(1, keepdims=True))


def apply(x, b, w):
    if x.shape != (len(b), 35) or w.shape[1:] != SIZE:
        raise ValueError("Invalid rate field")
    z = np.repeat(x[None], len(w), axis=0)
    if len(x):
        a = z[:, :, 2:].reshape(len(w), len(x), 3, 11)
        if np.any(a[:, :, :, 4:]):
            raise ValueError("Reserved coefficient already in use")
        a[:, :, :, 4:8] = (b@w.reshape(len(w), len(KNOTS), 12)).reshape(len(w), len(x), 3, 4)
    return z


def code():
    """Replace the raw pitch readout in a temporary training copy of CL1608."""
    source = pair.run.CPP.read_text()
    start = source.index("            double raw=a[0]")
    end = source.index("            if(policy==2", start)
    return source[:start]+"""
            double raw=a[0]+a[1]*z+a[2]*u[i]/24.+a[3]*v[i]/8.;
            double left=std::max(-8.,v[i]-x[0]), right=std::min(8.,v[i]+x[0]);
            double base=clamp(std::floor(raw+.32*v[i]-.10*u[i]+.5),left,right);
            double val=a[4]+a[5]*z+a[6]*u[i]/24.+a[7]*v[i]/8.;
            double fraction=std::tanh(val);
            double delta=std::floor(base+.5+fraction*(fraction>0?right-base:base-left));
""" + source[end:]


@contextmanager
def runtime():
    with TemporaryDirectory() as d:
        path = Path(d)/"room.cpp"
        path.write_text(code())
        with patch.object(pair.run, "CPP", path), pair.runtime() as operators:
            yield operators


def inputs():
    return [*screen.inputs(), PLAN, Path(__file__), Path(screen.__file__), pair.run.CPP]


def samples(files, feedback, subset, constants):
    for panel, g, row, _ in screen.records(files):
        if panel != subset:
            continue
        i = row["i"]
        path = previous.source(panel, i, "reset")
        files.append(path)
        r, = pair.read(path)
        state = old.audit.initial(r)["table"]
        slot = base.study.slot(i)
        with previous.config(panel, i, "reset", feedback):
            p = old.mechanics(slot, r, constants)
            e = pair.example(slot, r, p, "active")
        e.update(state=state, group=g, landing=screen.land(e), phase=basis(e["frames"]),
                 times=[pair.fit.timing.desynchronize(p, t) for t in (0, -6, 6)])
        yield e, row


def value(h, end):
    speed, rise, _, time, z = np.moveaxis(h[:, :, 1:4, :5], -1, 0)
    valid = (time > 0) & (time < end)
    n = np.cumprod(valid & (speed > .05) & (rise >= .045), axis=2)
    high = np.cumprod(valid & (speed > .05) & (rise >= .05), axis=2)
    margins = np.minimum((speed-.05)/.14, (rise-.045)/.024).clip(-1., 1.)
    a, b = np.moveaxis(np.where(valid, margins, -1.2)[..., :2], -1, 0)
    travel = np.where(valid[..., 0] & valid[..., 1], ((z[..., 1]-z[..., 0])/.04).clip(-.5, 1.5), 1.5)
    target = (1.1*n.sum(2)+.7*high.sum(2)+1.25*n[..., 0]+.65*n[..., 1]
              +.15*a+.45*b+.27*np.minimum(a, b)-.15*travel)
    return .32*target[0]+.30*target.mean(0)+.38*target.min(0), n[0].sum(1)


def evaluate(batch, w, play, sim):
    all_values, counts = [], []
    for e in batch:
        x = apply(e["landing"], e["phase"], w)
        u, q = play(e["p"][0], e, x, np.repeat(e["state"][None], len(w), axis=0))
        practice.common.validate(e, u)
        h = np.stack([sim(a, u, e["setup"]) for a in e["times"]])
        v, n = value(h, e["deadline"])
        cost = practice.common.base.motion.motion(e, q, u)[0]
        net = v-v[0]
        all_values.append(net+.40*net.clip(max=0)-.18*(cost-cost[0]))
        counts.append(n)
    return np.mean(all_values, 0)-.003*np.mean(w*w, axis=(1, 2, 3)), np.stack(counts)


def main():
    files = inputs()
    prior = previous.load()
    logs = []
    initial = np.array([.53, .34, .25, .23])
    scale = np.broadcast_to(initial, SIZE)
    zero = best = mean = np.zeros(SIZE)
    rng = np.random.default_rng(182803)
    constants = old.archive.sim.constants()
    older = set(practice.inputs())
    batch = [e for e in practice.prepare(older) if e["frames"] and e["p"][0][109] < .7]
    files.extend(older)
    assert len(batch) == 79
    for e in batch:
        e["phase"] = basis(e["frames"])
    with runtime() as (play, sim):
        practice.verify(batch, play)
        for e, row in samples(files, prior, "original", constants):
            u, _ = play(e["p"][0], e, e["landing"][None], e["state"][None].copy())
            np.testing.assert_array_equal(u[0], e["tape"])
            batch.append(e)
        assert len(batch) == 103
        print("ready", pair.cpu(), flush=True)
        for j in range(40):
            noise = .70*rng.standard_normal((24, *SIZE))+.72*rng.standard_normal((24, len(KNOTS), 1, 4))
            w = np.concatenate(([zero, best, mean], mean+noise*scale, mean-noise*scale)).clip(-3., 3.)
            v, n = evaluate(batch, w, play, sim)
            elite = np.argsort(-v, kind="stable")[:7]
            i = elite[0]
            best = w[i]
            mean = .25*mean+.75*w[elite].mean(0)
            scale = np.maximum(initial*.022, .45*scale+.55*w[elite].std(0))
            record = dict(epoch=j, gain=v[i], training=n[:, [0, i]].sum(0),
                          original=n[79:, [0, i]].sum(0), cpu=pair.cpu())
            logs.append(record)
            if j % 4 == 3:
                print(record, flush=True)
    out = dict(pins=src.pins(files), w=best, logs=logs, cpu=pair.cpu())
    with MODEL.open("x") as f:
        json.dump(out, f, default=lambda x:x.tolist(), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
