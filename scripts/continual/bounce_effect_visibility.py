"""CL1844. Match two existing responsive films, with their own optical coordinates."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import bounce_effect_audit as audit, wrist_reversal_play as wrist
from .bounce_effect_screen import ROOT, action, films, pair, base

PLAN = ROOT/"VISIBILITY.md"
LOCK = "9e93531762769a4c34c9a5b467ba45292ac4bfbfb672b5e9f0f23f855b9b6393"


def load(source, files):
    cost = source.with_name("cost-"+source.name.removesuffix(".gz"))
    files.extend([source, cost])
    r, = pair.read(source)
    timing = json.loads(cost.read_bytes())
    assert films.src.pins(list(map(Path, timing["pins"]))) == timing["pins"]
    return r, timing


def roster(files):
    params, _ = films.records("original", files)
    for i, data in enumerate(params):
        sources = [base.source(i, mode) for mode in ("prior", "active")]
        yield "CL1813", data["seed"], np.asarray(data["params"]), [load(s, files) for s in sources]
    constants = films.old.archive.sim.constants()
    for i in range(12):
        records = [load(wrist.ROOT/k/f"active-{i}.json.gz", files) for k in wrist.ROLES]
        with wrist.config(i, "landing", None):
            p = wrist.old.mechanics(i, records[0][0], constants)
        yield "CL1828", 182801+i, p, records


def match(first, second):
    table = {f["stamp"]: f for f in second}
    pairs = []
    for f in first:
        g = table.get(f["stamp"])
        if g is None:
            continue
        assert all(f[k] == g[k] for k in ("lo", "hi", "read", "gap"))
        pairs.append(dict(stamp=f["stamp"], read=f["read"], gap=f["gap"],
                          apparent=[f["apparent"], g["apparent"]]))
    return pairs


def one(roster, seed, p, records, simulate):
    a, b = [r for r, _ in records]
    assert seed == a["seed"] == b["seed"]
    assert all(a[k] == b[k] for k in ("warm", "idle", "prefix", "local_body", "level"))
    u = np.array([[t["issued"] for t in r["trace"][16:]] for r in (a, b)])/action.STEP
    np.testing.assert_array_equal(u, np.rint(u))
    hits, paths = simulate(p, u)
    for h, r in zip(hits, (a, b), strict=True):
        actual = np.asarray(films.old.archive.sim.values(r["contacts"])).reshape(-1, 5)
        np.testing.assert_allclose(h[h[:, 3] > 0, :5], actual, atol=1.e-7, rtol=0.)
    def eligible(h, r):
        stop = next((t["obs"]["now"] for t in r["trace"] if t["stopped"]), float("inf"))
        return any(t["started"] for t in r["trace"]) and 0 < h[1, 3] < h[2, 3] < stop
    ok = all(eligible(h, r) for h, r in zip(hits, (a, b), strict=True))
    pairs = match(*(audit.camera(r, timing, hits, paths) for r, timing in records)) if ok else []
    return dict(seed=seed, panel=roster, eligible=ok, frames=pairs)


def errors(changes):
    if not changes:
        return dict(n=0)
    actual, observed = np.array(changes).T
    nz = np.abs(actual) > 1.e-6
    predicted = np.where(np.abs(observed) > 1.e-6, np.sign(observed), 0)
    return dict(n=len(actual), nonzero=nz.sum(), same=(nz & (np.sign(actual) == predicted)).sum(),
                observed_zero=(predicted == 0).sum(), median_absolute=np.median(np.abs(actual-observed)),
                zero_median_absolute=np.median(np.abs(actual)), mae=np.mean(np.abs(actual-observed)),
                zero_mae=np.mean(np.abs(actual)))


def compare(rows):
    peak, frames, shared, shifted = [], [], [], []
    for item in rows:
        data = item["frames"]
        if not data:
            continue
        physical = np.array([f["gap"] for f in data])
        apparent = np.array([f["apparent"] for f in data])
        peak.append([np.diff(a.max(0))[0] for a in (physical, apparent)])
        for j in range(len(data)):
            delta = physical[j, 1]-physical[j, 0]
            frames.append((delta, apparent[j, 1]-apparent[j, 0]))
            if j+1 < len(data):
                shared.append(frames[-1])
                shifted.append((delta, apparent[j+1, 1]-apparent[j, 0]))
    return dict(n=len(rows), eligible=sum(r["eligible"] for r in rows), peak=errors(peak),
                small=errors([x for x in peak if abs(x[0]) <= 1.]), frames=errors(frames),
                aligned=errors(shared), shifted=errors(shifted))


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    files = [PLAN, Path(__file__), Path(audit.__file__), Path(audit.optical.__file__),
             Path(wrist.__file__), *wrist.inputs(), *audit.screen.inputs(), ROOT/"audit.json.gz"]
    with audit.runtime() as simulate:
        rows = [one(*entry, simulate) for entry in roster(files)]
    stats = {k: compare([r for r in rows if r["panel"] == k]) for k in ("CL1813", "CL1828")}
    print(stats)
    base.write(ROOT/"visibility.json.gz", dict(rows=rows, panels=stats,
               pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
