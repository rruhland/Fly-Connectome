"""CL1820. One-step consequence of a smaller first write on historical camera films."""
import json
from pathlib import Path

import numpy as np

from . import context_reuse_results as report
from .context_reuse_play import ROOT, base, old, src, motor, study, inputs
from .repeat_land_score import pair


def impulse(x, body):
    """At activation relative position and rate are zero. Recompute the effective rate."""
    z = np.repeat(x[None], 2, axis=0)
    if len(x):
        a = x[0]
        raw = a[2::11]+a[3::11]*np.clip((np.asarray(body)-.45)/.32, -1.5, 1.5)
        cap = min(a[0], 4. if a[1] > .120-1./30 else 8.)
        z[1, 0, 2:] = 0.
        z[1, 0, 2::11] = .75*np.clip(np.floor(raw+.5), -cap, cap)
    return z


def one(i, r, ref, constants, play, sim):
    state = old.audit.initial(r)["table"]
    p = base.mechanics(i, r, constants)
    with base.config(i, "active", base.folder(i)):
        e = pair.example(study.slot(i), r, p, "active")
    x = pair.fit.baseline(e)
    player = base.player
    fit = player.fit
    law = np.array(json.loads(player.FIT.read_bytes())["w"])[None]
    y = fit.apply(e, x, fit.basis(e), fit.projection(e["frames"]), law)[0]
    z = impulse(y, r["local_body"])
    u, q = play(p, e, z, np.repeat(state[None], 2, axis=0))
    base.checkup.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in r["trace"][16:]], atol=1.e-8, rtol=0.)
    if len(x):
        k = e["r"]["start"]
        step = u[:, k, 1:4]-u[:, k-1, 1:4]
        np.testing.assert_array_equal(.75*step[0], z[1, 0, 2::11])
        np.testing.assert_array_equal(step[1], np.floor(.75*step[0]+.5))
        _, actual, issued, tail = base.checkup.common.base.motion.motion(e, q, u)
    else:
        step = None
        actual, issued, tail = np.zeros((3, 2))
    hits = np.stack([sim(pair.fit.timing.desynchronize(p, k), u, e["setup"]) for k in range(-6, 7)])
    n, h = [np.stack([pair.run.fit.prev.count(a, e["deadline"], mm) for a in hits]) for mm in (45, 50)]
    np.testing.assert_array_equal(n[:, 0], ref["phases"])
    np.testing.assert_array_equal(h[:, 0], ref["high_phases"])
    assert (hits[:, :, 0, 3] > 0).all()
    return dict(n=n, h=h, speed=1000*hits[:, :, 0, 0], rise=1000*hits[:, :, 0, 1], step=step,
                measured=actual, issued=issued, tail=tail)


def stats(rows, role):
    indices = [int(r["choice"][role][0]) for r in rows]
    def take(name):
        return np.array([r[name][..., k] for k, r in zip(indices, rows, strict=True)])
    n, high = take("n"), take("h")
    old = np.array([r["n"][6, 0] for r in rows])
    out = dict(uses=sum(indices), changed=sum(k and r["step"] is not None for k, r in zip(indices, rows)),
               n=int(n[:, 6].sum()), high=int(high[:, 6].sum()), floor=int(n.min(1).sum()),
               strong=int(high.min(1).sum()), diff=report.delta(rows, n[:, 6]-old),
               displaced=int(((n[:, 6] == 0) & (old > 0)).sum()), measured=take("measured").sum(),
               issued=take("issued").sum(), tail=take("tail").max())
    for label in ("speed", "rise"):
        y = take(label)
        d = y-np.stack([r[label][:, 0] for r in rows])
        out[label] = dict(mean=y.mean(0), delta=report.delta(rows, d[:, 6]),
                          mean_delta=d.mean(0), worse=int((d[:, 6] < -1.e-6).sum()),
                          better=int((d[:, 6] > 1.e-6).sum()), robust=int((d.min(1) > 1.e-6).sum()))
    return out


def main():
    files = [ROOT/"IMPULSE.md", *inputs(), Path(__file__), Path(report.__file__), Path(pair.__file__)]
    constants = old.archive.sim.constants()
    rows = []
    with pair.runtime() as (play, sim):
        for g in range(8):
            memory = motor.Memory([])
            source = base.ROOT/f"check-{g}.json.gz"
            files.append(source)
            ref = pair.read(source)
            assert src.pins(list(map(Path, ref["pins"]))) == ref["pins"]
            for r in ref["rows"]:
                i = r["i"]
                p = base.source(i, "active")
                files.append(p)
                a, = pair.read(p)
                key = a["local_body"], np.asarray(a["prefix"]["origin"][1:4])/motor.STEP
                choice = {k:memory.choose(*key, k) for k in motor.ROLES}
                memory.add(*key, motor.observe(a["detections"]))
                detail = one(i, a, r["active"], constants, play, sim)
                rows.append(dict(detail, i=i, history=g, choice=choice, level=r["level"]))
            print(g, pair.cpu(), flush=True)
    parts = dict(all=rows, weak=[r for r in rows if r["level"] < .7],
                 lively=[r for r in rows if r["level"] > .7], later=[r for r in rows if r["i"] % 6])
    result = {k:{role:stats(v, role) for role in motor.ROLES} for k, v in parts.items()}
    base.write(ROOT/"impulse.json.gz", dict(rows=rows, stats=result, pins=src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
