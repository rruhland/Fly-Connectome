"""CL1895. Offline reissue from previously rendered camera histories."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import shared_reversal as policy
from .shared_reversal import ROLES

ROOT = Path("artifacts/cl1895_shared_reversal")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "2ac6783d251b46daff995d19f210ba06f086c98f04ba5cdac7f85383bbde2027"
DATA = ROOT/"results.json.gz"
PANELS = ("development", "varied", "raised40", "raised80", "lively")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def outputs(path, obj):
    data = json.dumps(obj, default=lambda x:x.tolist(), allow_nan=False, separators=(",", ":")).encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == data
    else:
        with path.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))


def diagnostic(n):
    """Fixed CL1887 choice 346. Evaluator-only extreme, no control use."""
    j = np.arange(n)
    return np.where(j < 5, 0., np.where((j >= 7) & (j < 9), 1., -1.))


def variants(x, frames):
    obs = [(t["effect"]["n"], t["choice"]["ratio"], t["choice"]["originalH"]) for t in frames]
    weights = np.array([[policy.signed_weight(j, *z, k) for j, z in enumerate(obs)] for k in ROLES[:-1]])
    w = np.vstack((weights, diagnostic(len(obs))))
    return policy.blend(x, w), w


def source_inputs(files):
    from . import setup_generalization_score as varied, release_coverage as raised
    from . import depth_rescue as lively, short_flight as short, subread_velocity_audit as audit
    from . import motion_alternative as physical
    from . import subread_velocity_menu as menu

    cached = raised.ROOT / "results.json.gz"
    files.extend([cached, short.ROOT/"results.json.gz", lively.ROOT/"results.json.gz", audit.SUMMARY,
                  menu.MENU, varied.SCALE, varied.RESULT, varied.table_observer.TRAIN, varied.pair.run.CPP,
                  *(Path(m.__file__) for m in (varied, varied.panel, raised, lively, short, physical,
                     varied.table_observer, varied.old, varied.old.films, varied.mechanical, varied.bench,
                     varied.pair, varied.pair.common, varied.pair.fit.law, varied.pair.fit.timing,
                     varied.mechanical.prior.verifier, varied.mechanical.prior.verifier.quality,
                     varied.mechanical.prior.verifier.quality.motion_quality))])
    rows = read(cached)["rows"]
    constants = varied.old.archive.sim.constants()
    scale = np.array(json.loads(varied.SCALE.read_bytes())["models"][-1]["scale"])
    knowledge = varied.table_observer.learned()
    fit = varied.bench.governor.screen.weights()
    observed = read(menu.MENU)["rows"]
    trial = {r["seed"]: r for r in observed if r["cut"] == 5}
    for name in PANELS:
        varied_panel = name == "varied"
        deep = name == "lively"
        count, holds = (36, 2) if varied_panel else (24, 4)
        law = (lively if deep else short).law("online")
        for i in range(count+holds):
            if varied_panel:
                path, cfg = varied.panel.path(i), varied.panel.config(i)
            elif deep:
                path, cfg = lively.path(i, "online"), lively.config(i, "online")
            elif name == "development":
                path, cfg = short.path(i, "online"), short.config(i, "online")
            else:
                height = int(name[-2:])
                path, cfg = raised.path(i, height), raised.config(i, height)
            film, _ = varied.fetch(path, files)
            if i >= count:
                assert film["level"] is None and not any(t["started"] for t in film["trace"])
                yield name, i, film, None, None
                continue
            with cfg as slot:
                j = slot if varied_panel else i
                if varied_panel or deep:
                    p = varied.old.mechanics(j, film, constants)
                    state = varied.ready(film, knowledge, scale)[1]
                else:
                    assert rows[i]["seed"] == film["seed"]
                    old = rows[i]["0" if name == "development" else str(height)]
                    p, state = np.asarray(old["params"]), np.asarray(old["state"])
                e = varied.bench.prepare(j, film, p, state, law, fit)
            if deep and e["switch"] is not None:
                sign = e["frames"][e["switch"]]["depthChange"]["sign"]
                e["x"] = lively.control.skill.command(e, np.asarray(law["depth"])[None], sign)[0]
            yield name, i, film, e, trial.get(film["seed"]) if name == "development" else None


def onset(mask, time):
    ids = np.flatnonzero(mask)
    return None if not len(ids) else float(time[ids[0]])


def experiment(name, i, r, e, ref, play, sim):
    from . import setup_generalization_score as source, motion_alternative
    x, w = variants(e["x"], e["frames"])
    u, q, slots = source.mechanical.evaluate(e, r, x, play, sim)
    p, = e["p"]
    start, stop = e["r"]["start"], e["stop"]
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0], [z["measured"][1:4] for z in r["trace"][16:]], atol=1.e-8, rtol=0)
    h = sim(p, u[:1], e["setup"])[0]
    np.testing.assert_allclose(h[h[:, 3]>0, :5], np.array(e["r"]["expected"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0)
    for key, mm in (("n", 45), ("high", 50)):
        assert slots[0][key] == source.old.check.count(r, mm)
    if ref is not None:
        for key, scores in zip(("n", "high"), ref["scores"], strict=True):
            assert slots[-1][key] == scores[0][ref["index"][346 if len(ref["index"]) > 1 else 0]]
    clock = np.array([t["obs"]["now"] for t in r["trace"][16:]])
    np.testing.assert_allclose(clock, (np.arange(len(clock))+p[107])/30, atol=1.e-8, rtol=0)
    for j, slot in enumerate(slots):
        first = onset((u[j] != u[0]).any(1), clock)
        moved = onset((abs(q[j]-q[0]) >= .5*(360./4096.)).any(1), clock)
        cutoff = min((slots[k]["hits"][1,3] if len(slots[k]["hits"]) > 1 else 0.) for k in (0,j))
        slot.update(issue=first, moved=moved, before_issue=first is not None and first < cutoff,
                    before_move=moved is not None and moved < cutoff, weights=w[j], pitch=u[j,:,1:4].astype(int))
        if first is not None:
            assert start is not None and first >= clock[start+5]
        if start is None:
            assert first is None
        # Extend each real cutoff, retaining the last issued reference for 500 ms.
        slot["complete"] = None
        if start is not None and stop < len(u[j]):
            tape = np.pad(u[j], ((0,max(0,stop+15-len(u[j]))),(0,0)), mode="edge")
            assert np.all(tape[stop:] == tape[stop-1])
            measured = motion_alternative.measured(p, tape)
            np.testing.assert_allclose(measured[:len(q[j]),1:4], q[j], atol=1.e-8, rtol=0)
            slot["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0), axis=1).sum()
    return dict(seed=r["seed"], i=i, panel="original" if name=="varied" else name,
                start=start, stop=stop, **dict(zip(ROLES, slots, strict=True)))



def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    from . import setup_generalization_score as source
    files = [PLAN, Path(__file__), Path(policy.__file__)]
    rows = {key: [] for key in PANELS}
    holds = {key: [] for key in PANELS}
    with source.pair.runtime() as (play, sim):
        for name, i, film, example, ref in source_inputs(files):
            if example is None:
                holds[name].append(film["seed"])
                continue
            item = experiment(name, i, film, example, ref, play, sim)
            rows[name].append(item)
            if i+1 == (36 if name == "varied" else 24):
                print(name, round(source.pair.cpu(), 3), {k: sum(a[k]["n"] for a in rows[name])
                                                         for k in ROLES}, flush=True)
    outputs(DATA, dict(rows=rows, holds=holds, pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files}))
    print("CPU", source.pair.cpu())


if __name__=="__main__":
    main()
