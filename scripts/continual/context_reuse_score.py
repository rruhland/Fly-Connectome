"""CL1820. Independently check both physical paths and a diagnostic first-write intervention."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from . import context_reuse_play as study
from .context_reuse_play import ROOT, base, old, src, trial, motor, fit
from .repeat_land_score import pair

AUTHORITY = ROOT/"AUTHORITY.md"
STARTS = np.array(list(product((-64., 64.), repeat=9))).reshape(512, 3, 3)


def authority(e, state, p, x, play, sim, reference):
    """Evaluator-only extremes over the first three writes, holding images fixed."""
    z = np.repeat(x[None], len(STARTS)+1, axis=0)
    z[1:, :3, 2:] = 0.
    z[1:, :3, 2::11] = STARTS[:, :len(x)]
    u, _ = play(p, e, z, np.repeat(state[None], len(z), axis=0))
    base.checkup.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    hits = np.stack([sim(pair.fit.timing.desynchronize(p, k), u, e["setup"]) for k in (-6, 0, 6)])
    n = np.stack([pair.run.fit.prev.count(h, e["deadline"], 45) for h in hits])
    np.testing.assert_array_equal(n[:, 0], reference["phases"][::6])
    speed, rise = np.moveaxis(hits[:, :, 0, :2], -1, 0)
    assert (hits[:, :, 0, 3] > 0).all()
    most = int(np.argmax(n.min(0)*(n.max()+1)+n[1]))
    high = int(np.argmax(rise.min(0)))
    rows = {}
    for name, idx in (("reset", 0), ("height", high), ("power", most)):
        rows[name] = dict(index=idx, speed=speed[:, idx], rise=rise[:, idx], n=n[:, idx])
    return dict(rows=rows, any=np.max(n[1]), speed=np.max(speed[1]), rise=np.max(rise[1]),
                favorable=int(np.sum(n[1, 1:] > n[1, 0])), distinct=len(np.unique(u, axis=0)))


def check(i, row, state, p, w, play, sim):
    e = pair.example(i, row, p, "active")
    f = fit.features(e["frames"], e["origin"])
    x = motor.rates(e["x"], f, w[None])
    u, q = play(p, e, x, state[None].copy(), detail=True)
    base.checkup.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in row["trace"][16:]],
                               atol=1.e-8, rtol=0.)
    for j, t in enumerate(e["frames"]):
        k = e["r"]["start"]+j
        a = u[0, k-1, 1:4]-e["origin"]
        v = u[0, k-1, 1:4]-u[0, k-2, 1:4]
        body = q[0, k, 3:6]
        np.testing.assert_allclose(body, t["rateReadout"]["body"], atol=1.e-9, rtol=0.)
        np.testing.assert_array_equal(q[0, k, 6:9], t["encoder"])
        d = x[0, j]
        rate = d[2::11]+d[3::11]*np.clip((body-.45)/.32, -1.5, 1.5)+d[4::11]*a/24+d[5::11]*v/8
        np.testing.assert_allclose(rate, t["descent"]["raw"], atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(t["projectedY"] or 0., f[3][j], atol=1.e-9, rtol=0.)
    n, h = base.checkup.common.grade(sim, e, u)
    actual = sim(p, u, e["setup"])[0]
    np.testing.assert_allclose(actual[actual[:, 3] > 0, :5], np.array(e["r"]["expected"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0.)
    assert base.check.count(row, 45) == n[6, 0] and base.check.count(row, 50) == h[6, 0]
    return dict(phases=n[:, 0], high_phases=h[:, 0], floor=int(n.min()), strong=int(h.min()))


def one(panel, i, ref, w, files, constants, play, sim):
    slot = base.study.slot(i)
    seed = (181301 if panel == "original" else 182001)+i
    records, proof, ends, bank = {}, {}, {}, {}
    out = dict(i=i, seed=seed, proof=proof)
    for role in study.MOTORS:
        if panel == "original" and role == "reset":
            path = study.source(panel, i, role)
            files.append(path)
            records[role], = pair.read(path)
            bank[role] = old.audit.initial(records[role])["table"]
            assert ref["seed"] == records[role]["seed"] == seed
            if i < 48:
                out[role] = ref["active"]
            continue
        with study.config(panel, i, role, w):
            r, proof[role], ends[role], bank[role] = old.verify(slot, study.mode(i), files)
            assert not proof[role]["removed"] and r["seed"] == seed
            records[role] = r
    a, b = records.values()
    assert all(a[k] == b[k] for k in ("warm", "idle", "prefix", "release_z", "local_body", "level"))
    np.testing.assert_array_equal(bank["reset"], bank["always"])
    if i >= 48:
        assert all(r["level"] is None and not any(t["started"] for t in r["trace"]) for r in (a, b))
        return out
    j = base.check.check.difference(a, b, True)
    if j is None:
        assert a["detections"] == b["detections"]
    else:
        stamp = next(t["obs"]["now"] for t in a["trace"] if t["i"] == j)
        before = [[d for d in r["detections"] if d["gate"]["read"] <= stamp] for r in (a, b)]
        assert before[0] == before[1]
        out["before_collision"] = bool(a["contacts"] and stamp < a["contacts"][0]["time"])
    out.update(first=j, level=a["level"], body=a["local_body"],
               origin=np.array(a["prefix"]["origin"][1:4])/motor.STEP,
               lesson={role:motor.observe(r["detections"]) for role, r in records.items()})
    with study.config(panel, i, "reset", w):
        p = old.mechanics(slot, a, constants)
        for role, end in ends.items():
            r = records[role]
            with trial.config(slot):
                data, = base.check.compare(trial.group(slot), dict(prior=[r]), dict(prior=end))
            if role == "always":
                phases = check(slot, r, bank[role], p, w, play, sim)
            else:
                law = np.array(json.loads(base.player.FIT.read_bytes())["w"])[None]
                phases = base.checkup.check_motor(slot, "active", r, p, bank[role], law, play, sim)
            out[role] = base.compact(data["prior"], r, phases)
        if panel == "original":
            e = pair.example(slot, a, p, "active")
            x = pair.fit.baseline(e)
            player = base.player
            law = np.array(json.loads(player.FIT.read_bytes())["w"])[None]
            y = player.fit.apply(e, x, player.fit.basis(e), player.fit.projection(e["frames"]), law)[0]
            out["authority"] = authority(e, bank["reset"], p, y, play, sim, out["reset"])
    return out


def path(panel, g):
    return ROOT/f"{panel}-check-{g}.json.gz"


def main(panel, start, end):
    w = study.load()
    constants = old.archive.sim.constants()
    first = pair.cpu()
    with pair.runtime() as (play, sim):
        for g in range(start, end):
            if path(panel, g).exists():
                continue
            files = [*study.inputs(), AUTHORITY, Path(__file__), Path(pair.__file__),
                     Path(base.checkup.__file__), Path(base.check.__file__), Path(old.__file__)]
            if panel == "original":
                ref = base.ROOT/f"check-{g}.json.gz"
                files.append(ref)
                data = pair.read(ref)
                assert src.pins(list(map(Path, data["pins"]))) == data["pins"]
                indices = [r["i"] for r in data["rows"]]
                source = data["rows"]
            else:
                indices = range(4*g, 4*g+4)
                source = [None]*4
            rows = []
            for i, ref in zip(indices, source, strict=True):
                rows.append(one(panel, i, ref, w, files, constants, play, sim))
                print(panel, i, pair.cpu(), flush=True)
            cost = sum(x["cpu"] for r in rows for x in r["proof"].values())
            out = dict(rows=rows, cpu=pair.cpu()-first, simulation=cost, pins=src.pins(files))
            base.write(path(panel, g), out)
            first = pair.cpu()


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
