"""CL1714. Diagnostic reissue of the unchanged CL1710 commands."""
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch

import numpy as np


ROOT = Path("artifacts/cl1714_repeat_cause")
FILMS = ROOT.parent / "cl1699_paired_spin_drive/recent.json.gz"
TAPES = ROOT.parent / "cl1710_delay_readout/results.json.gz"
BRANCHES = ("original", "plane", "x", "y", "both", "each")
PLAYERS = ("prior", "signed", "reverse", "first")


def diagnostic(source, name):
    """Apply only after the impact update. count is incremented after the impulse."""
    if name not in BRANCHES:
        raise ValueError(name)
    edge = "if(r>.076) return count;"
    contact = "auto hit=hits+5*count++;"
    assert source.count(edge) == source.count(contact) == 1
    if name == "plane":
        return source.replace(edge, "if(r>.076 && count<2) return count;")
    if name == "original":
        return source
    condition = "count>=1" if name == "each" else "count==1"
    update = {"x": "v[0]=0;", "y": "v[1]=0;"}.get(name, "v[0]=v[1]=0;")
    return source.replace(contact, f"if({condition}){{{update}}}\n{contact}")


def counts(h, deadline, mm=45):
    """Consecutive powers from physical contact two. No credit for absent rows."""
    speed, rise, _, time, _ = np.moveaxis(h[..., 1:, :], -1, 0)
    ok = (speed > .05) & (rise >= mm / 1000) & (time > 0) & (time < deadline)
    return np.cumprod(ok, axis=-1).sum(axis=-1)


def first_failure(hit, deadline):
    speed, rise, radius, time, _ = hit
    if not time:
        return ["absent"]
    return [cause for cause, fail in (
        ("outside", radius > .076), ("late", time >= deadline),
        ("slow", speed <= .05), ("low", rise < .045)) if fail]


def reissue(simulators, shift, r, film, arm):
    p = np.array(film["params"])
    assert all(film[k] == r[k] for k in ("seed", "offer", "group"))
    assert p[109] == r["level"]
    u = np.repeat(np.array(film["tape"])[None], len(PLAYERS), axis=0)
    u[:, :, 1:4] = np.array(r["pitch"])
    if arm < 0:
        np.testing.assert_array_equal(u[0], film["tape"])
        np.testing.assert_array_equal(p[31:58], r["response"])
    p[31:58] = r["response"]
    deadline = (film["stop"] + p[107]) / 30
    assert np.all(u[:, film["stop"]:] == u[:, film["stop"] - 1:film["stop"]])
    branches = {}
    for key, simulate in simulators.items():
        h = np.stack([simulate(shift(p, k), u) for k in (0, -6, 6)])
        n = counts(h, deadline)
        record = dict(hits=n[0].tolist(), high=counts(h[0], deadline, 50).tolist(),
                      floor=n.min(axis=0).tolist(), tail=counts(h[0], np.inf).tolist())
        if key == "original":
            base = h
            if arm < 0:
                expected = np.array(film["expected"]).reshape(-1, 5)
                np.testing.assert_allclose(h[0, 0, h[0, 0, :, 3] > 0], expected, atol=1e-7, rtol=0)
            for metric in ("hits", "high", "floor"):
                assert r[metric] == record[metric]
        else:
            np.testing.assert_array_equal(h[:, :, :2], base[:, :, :2])
        branches[key] = record

    rows = []
    for j, actor in enumerate(PLAYERS):
        n = branches["original"]["hits"][j]
        missed = n + 1
        plane = simulators["plane"](p, u[j:j+1])[0]
        np.testing.assert_array_equal(plane[:missed], base[0, j, :missed])
        if plane[missed, 2] > .076:
            assert not base[0, j, missed, 3]
        else:
            np.testing.assert_array_equal(plane[missed], base[0, j, missed])
        causes = first_failure(plane[missed], deadline)
        assert causes
        rows.append(dict(seed=r["seed"], arm=arm, offer=r["offer"], group=r["group"],
                         actor=actor, level=r["level"], deadline=deadline, failure=causes,
                         missed=plane[missed].tolist(), gap=plane[missed, 3]-plane[missed-1, 3],
                         scores={k: {m: values[j] for m, values in b.items()}
                                 for k, b in branches.items()}))
    return rows


def summarize(rows):
    by_branch = {}
    for key in BRANCHES:
        b = [r["scores"][key] for r in rows]
        n = np.array([s["hits"] for s in b])
        d = n - [r["scores"]["original"]["hits"] for r in rows]
        groups = [int(sum(change for r, change in zip(rows, d, strict=True) if r["group"] == g))
                  for g in range(4)]
        by_branch[key] = dict(total=int(n.sum()), gained=int(d.clip(min=0).sum()),
                              lost=int(-d.clip(max=0).sum()), by_group=groups,
                              reached=[int((n >= k).sum()) for k in (1, 2, 3, 4, 8)],
                              **{m: sum(r[m] for r in b) for m in ("high", "floor", "tail")})
    failure = {}
    for r in rows:
        k = str(r["scores"]["original"]["hits"])
        reasons = "+".join(r["failure"])
        bucket = failure.setdefault(k, {})
        bucket[reasons] = bucket.get(reasons, 0) + 1
    return dict(branches=by_branch, failure=failure)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def pins(files):
    return {str(f.resolve().relative_to(Path.cwd())): sha256(f.read_bytes()).hexdigest() for f in files}


def evaluate():
    from . import drop_timing as timing, sliding_impact as fork
    films, tapes = read(FILMS), read(TAPES)
    for x in (films, tapes):
        assert pins(map(Path, x["pins"])) == x["pins"]
    assert tuple(tapes["modes"]) == PLAYERS
    lookup = {f["seed"]: f for f in films["rows"]}
    assert len(lookup) == 24
    files = [Path(__file__), ROOT / "PROTOCOL.md", FILMS, TAPES, Path(fork.__file__),
             fork.CONTACT, fork.sim.CPP, Path(timing.__file__)]
    rows, stats = {}, {}
    with ExitStack() as stack:
        source = fork.source()
        sims = {}
        for k in BRANCHES:
            with patch.object(fork, "source", return_value=diagnostic(source, k)):
                sims[k] = stack.enter_context(fork.runtime())
        for panel, assignments in tapes["data"].items():
            rows[panel] = []
            for i, r in enumerate(assignments):
                arm = (i // 6) % 4 if panel == "switch" else -1
                rows[panel].extend(reissue(sims, timing.desynchronize, r, lookup[r["seed"]], arm))
            assert len({(r["seed"], r["arm"], r["actor"]) for r in rows[panel]}) == len(rows[panel])
            stats[panel] = {}
            for actor in PLAYERS:
                selected = [r for r in rows[panel] if r["actor"] == actor]
                stats[panel][actor] = {
                    strength: summarize([r for r in selected if (r["level"] > .7) == lively])
                    for strength, lively in (("weak", False), ("lively", True))}
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = process_time() + children.ru_utime + children.ru_stime
    return dict(stats=stats, rows=rows, cpu=cpu, pins=pins(files))


if __name__ == "__main__":
    result = evaluate()
    with (ROOT / "results.json.gz").open("xb") as out:
        out.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(result["cpu"])
