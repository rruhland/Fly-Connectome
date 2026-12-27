"""CL1901. Reconcile optically responsive simulation with independent tape reissues."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
from hashlib import sha256
from time import monotonic, sleep

import numpy as np

from . import blade_reaction as study, blade_reaction_render as render
from .blade_reaction import ROOT, ROLES

RESULT = ROOT/"results.json.gz"


def reaction_source(base):
    """Inject a normal velocity jump into the grader after the normal impulse."""
    trigger = "v=v-n*((1+apparent)*approach);"
    assert base.count(trigger) == 1
    effect = """
        double kick = (.0027/.100)*(1+apparent)*approach;
        double total = modes[0].g+modes[1].g;
        for(auto& mode:modes) mode.v += kick/total;
    """
    return base.replace(trigger, trigger+effect)


@contextmanager
def runtime(pair):
    with pair.runtime() as (play, old):
        text = reaction_source(pair.fit.motor.source())
        with (patch.object(pair.fit.law, "source", lambda _:text),
              pair.fit.law.runtime(pair.fit.fork) as new):
            yield play, old, new


def first_change(a, b, key):
    for x, y in zip(a["trace"], b["trace"], strict=True):
        if x[key] != y[key]:
            return x["obs"]["now"]


def counterpart(pair, e, sim):
    u = e["tape"][None]
    n, z = pair.common.grade(sim, e, u)
    hits = sim(e["p"][0], u, e["setup"])[0]
    return dict(n=n[6, 0], high=z[6, 0], floor=n[:, 0].min(), strong=z[:, 0].min(),
                phases=n[:, 0], high_phases=z[:, 0], hits=hits[hits[:, 3] > 0])


def travel(e, measured):
    if e["r"]["start"] is None or e["stop"] == len(e["tape"]):
        return
    s = e["stop"]
    u = np.pad(e["tape"], ((0, max(0, s+15-len(e["tape"]))), (0, 0)), mode="edge")
    assert np.all(u[s:] == u[s-1])
    q = measured(e["p"][0], u)
    return np.linalg.norm(np.diff(q[s:s+16], axis=0), axis=1).sum()


def load(path, pair, files):
    cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
    deadline = monotonic()+180
    while not cost.exists() or not cost.read_bytes().endswith(b"\n"):
        if monotonic() > deadline:
            raise FileNotFoundError(cost)
        sleep(1.)
    proof = json.loads(cost.read_bytes())
    assert proof["pins"][str(path)] == sha256(path.read_bytes()).hexdigest()
    files.extend([path, cost])
    film, = pair.read(path)
    gates = [d["gate"] for d in film["detections"]]
    gate = next((g["read"] for g in gates if g["verified"]), None)
    assert gate == next((t["obs"]["now"] for t in film["trace"] if t["started"]), None)
    stamps = {stamp for stamp, _, first, last in proof["receipts"][0] if first <= last <= stamp}
    assert all(g["stamp"] in stamps and g["stamp"] <= g["read"] for g in gates)
    return film, proof["cpu"]


def run(d, panel, i, files, fit, constants, play, old, new, measured, cache):
    src = render.condition(panel)
    base = src.ROOT
    films, proofs = {}, {}
    for k in ROLES:
        path = src.path(i, k)
        films["original_"+k], _ = load(path, d.pair, files)
        new_path = ROOT/panel/path.relative_to(base)
        films["reaction_"+k], proofs[k] = load(new_path, d.pair, files)
    a = films["original_online"]
    row = dict(panel=panel, i=i, seed=a["seed"], generation=proofs)
    assert a["seed"] == src.FIRST+i
    for film in films.values():
        assert all(film[k] == a[k] for k in ("seed", "level", "prefix", "warm", "idle", "local_body"))
        if i >= 24:
            assert film["level"] is None and not any(t["started"] for t in film["trace"])
            assert not film["contacts"]
        else:
            assert all(film["contacts"][0][k] == a["contacts"][0][k]
                       for k in ("time", "radius", "z", "speed", "outgoing"))
    if i >= 24:
        return row
    end = min(map(d.replay.stop, films.values()))
    with src.config(i, "online"), patch.object(d, "study", src):
        if panel == "short":
            assert cache[i]["seed"] == a["seed"]
            p = np.asarray(cache[i]["params"])
        else:
            p = d.old.mechanics(i, a, constants)
        state = d.old.audit.initial(a)["table"]
        row.update(params=p, state=state)
        assert min(p[130], p[135]) > 0.
        for which, f in films.items():
            k = which.split("_")[1]
            actor = which.startswith("reaction")
            sim, other = (new, old) if actor else (old, new)
            rec = d.issue(i, k, f, p, state, fit, play, sim, end)
            e = d.pair.example(i, f, p, "active")
            cmd = e["tape"][None]
            h = sim(p, cmd, e["setup"])[0]
            if actor:
                opening = h[h[:, 3] > 0]
                np.testing.assert_allclose(-study.RATIO*(1+opening[:, 6])*opening[:, 5],
                                           [c["reaction"] for c in f["contacts"]], atol=1e-9, rtol=0)
            rec["other"] = counterpart(d.pair, e, other)
            rec["tail500"] = travel(e, measured)
            row[which] = rec
    row["first"] = {}
    for pair, x, y in (("physics", "original_online", "reaction_online"),
                       ("old_updates", "original_fixed", "original_online"),
                       ("new_updates", "reaction_fixed", "reaction_online")):
        f, g = films[x], films[y]
        dt = {k:first_change(f, g, k) for k in ("obs", "issued", "measured")}
        if pair == "physics":
            assert dt["issued"] is None or dt["obs"] <= dt["issued"]
        if dt["measured"] is not None:
            assert dt["issued"] < dt["measured"]
        row["first"][pair] = dt
    return row


def main():
    from . import depth_rescue_score as d, motion_alternative
    cache = ROOT.parent/"cl1884_short_flight/results.json.gz"
    files = [cache, study.PLAN, Path(__file__), d.pair.run.CPP, d.pair.fit.fork.CONTACT,
             d.pair.fit.fork.sim.CPP, *(Path(m.__file__) for m in (
                 study, render, d, d.old, d.old.audit, d.bench, d.pair, d.pair.fit.law, d.pair.fit.motor,
                 d.pair.fit.timing, d.pair.common, d.replay.verifier, d.replay.verifier.quality,
                 d.replay.verifier.quality.motion_quality, motion_alternative))]
    fit = d.bench.governor.screen.weights()
    constants = d.old.archive.sim.constants()
    rows, holds = [], []
    cached = d.pair.read(cache)["rows"]
    with runtime(d.pair) as backend:
        for panel, i in study.roster():
            rec = run(d, panel, i, files, fit, constants, *backend, motion_alternative.measured, cached)
            (holds if i == 24 else rows).append(rec)
            print(panel, i, d.pair.cpu(), flush=True)
    pins = d.films.src.pins(files)
    assert len(rows) == 24 and len(holds) == 2
    out = dict(rows=rows, holds=holds, pins=pins)
    if RESULT.exists():
        assert d.pair.read(RESULT) == json.loads(json.dumps(out, default=lambda x:x.tolist()))
    else:
        d.sessions.base.write(RESULT, out)


if __name__ == "__main__":
    main()
