"""CL1887. Evaluator only. Bound what perfect interval discrimination could buy."""
from pathlib import Path
import gzip
import json

import numpy as np

from .subread_velocity import classify
from .subread_velocity_replay import ROOT, DATA, SHORT, PATHS, digest, read
from .subread_velocity_score import calibration, possible

PLAN = ROOT / "MENU.md"
LOCK = "dc489bf0d30a966da797c1fb8d83af39ae78e71ea536fef0f0db2a4e91302f9a"
MENU = ROOT / "menu.json.gz"
SUMMARY = ROOT / "menu-summary.json"
CUTS = (0, 3, 5)


def choices(e, library, k):
    from . import short_lift as base, short_lift_extremes as extra
    start, stop, tape = e["r"]["start"], e["stop"], e["tape"]
    if start is None or start+k >= stop:
        return tape[None], np.array([0])
    at = start+k
    own = base.increments(tape, start, stop)
    rates = [base.shifted(v, stop-start)[:, k:] for v in (own, *library)]
    rates.append(extra.rates(stop-at))
    raw = np.concatenate(rates)
    menu = np.repeat(tape[None], 1+len(raw), axis=0)
    menu[1:, at:stop, 1:4] = base.project(raw, e["x"][k:], e["origin"],
                                         tape[at-2, 1:4], tape[at-1, 1:4])
    menu[:, stop:, 1:4] = menu[:, stop-1:stop, 1:4]
    np.testing.assert_array_equal(menu[0], menu[1])
    assert (menu[:, :at] == tape[:at]).all()
    unique, index = np.unique(menu, axis=0, return_inverse=True)
    return unique, index.reshape(-1)


def grades(sim, p, u, deadline):
    from . import short_lift
    def one(path):
        h = np.stack([sim(p, tape, path) for tape in u])
        return np.stack([short_lift.counts(h, deadline, mm)[0] for mm in (45, 50)])
    return np.stack([one(path) for path in PATHS[:3]], axis=1).astype(np.int8)


def best(y, classes=None):
    """Sum of the best per-class sums, upper bound assuming hindsight within each offer."""
    if classes is None:
        return int(y.sum(axis=0).max())
    return sum(best(y[classes == c]) for c in np.unique(classes))


def readouts(info, k, prior):
    if k == 0 or str(k) not in info["paths"]["base"]["samples"]:
        return {}
    obs = [info["paths"][p]["samples"][str(k)]["observed"] for p in PATHS[:3]]
    return {name: classify([a[name] for a in obs], prior).tolist() for name in obs[0]}


def compare(raw, baseline, assignments):
    scores = np.array(raw)
    original = scores[:, baseline]
    good = scores.max(axis=1)
    common = best(scores)
    extra = int(good.sum()-common)
    assert possible(scores) == (extra == 0)
    return dict(base=original.tolist(), maximum=good.tolist(), minimum=scores.min(axis=1).tolist(),
                optimal=(scores == good[:, None]).sum(axis=1).tolist(),
                shared=int((scores == good[:, None]).all(axis=0).sum()), common=common, extra=extra,
                potential={k: best(scores, np.asarray(z))-common for k, z in assignments.items()})


def headline(rows, index):
    records = [compare(row["scores"][index], row["index"][0], row["classes"]) for row in rows]
    def mat(name):
        return np.array([r[name] for r in records])
    shared = mat("shared")
    return dict(offers=len(records), distinct=sum(len(row["scores"][0][0]) for row in rows),
                original=mat("base").sum(0).tolist(), maximum=mat("maximum").sum(0).tolist(),
                with_gain=(mat("maximum") > mat("base")).sum(0).tolist(),
                with_loss=(mat("minimum") < mat("base")).sum(0).tolist(),
                pairs=(mat("maximum") >= 2).sum(0).tolist(), three=(mat("maximum") >= 3).sum(0).tolist(),
                one_choice=int(mat("common").sum()), extra=int(mat("extra").sum()),
                no_common=[r["seed"] for r, n in zip(rows, shared, strict=True) if n == 0],
                records=records)


def summarize(rows):
    out = {}
    for k in CUTS:
        part = [r for r in rows if r["cut"] == k]
        out[str(k)] = {str(mm): headline(part, i) for i, mm in enumerate((45, 50))}
        graded = [dict(row, scores=row["floor"]) for row in part if "floor" in row]
        if graded:
            out[str(k)]["timing"] = {str(mm): headline(graded, i) for i, mm in enumerate((45, 50))}
    return out


def collect():
    assert digest(PLAN) == LOCK
    from . import short_flight as study, rim_authority_setup as bank, drop_timing as timing
    from . import short_lift as base, short_lift_extremes as extra, between_reads as replay

    pair = study.pair
    original = read(DATA)
    assert all(digest(Path(p)) == h for p, h in original["pins"].items())
    controls = [base.ROOT / name for name in ("results.json.gz", "extremes.json.gz")]
    files = [PLAN, DATA, SHORT, *controls, Path(__file__), Path(timing.__file__),
             Path(base.__file__), Path(extra.__file__)]
    prior, extended = map(read, controls)
    library, ids, _ = base.library_files(bank, pair, files)
    assert ids == prior["library"] and len(ids) == 111
    early = [r for r in original["rows"] if r["roster"] != "1884"]
    held = [r for r in original["rows"] if r["roster"] == "1884"]
    means = {k: calibration([r for r in early if str(k) in r["paths"]["base"]["samples"]], str(k))
             for k in (3, 5)}
    rows, cache = [], []
    with replay.runtime() as sim:
        for i, case in enumerate(read(SHORT)["rows"]):
            p, info = np.array(case["params"]), held[i]
            film, = pair.read(study.path(i, "online"))
            assert case["seed"] == info["seed"] == film["seed"] == prior["rows"][i]["seed"]
            with study.config(i, "online"):
                e = pair.example(i, film, p, "active")
            for k in CUTS:
                u, index = choices(e, library, k)
                pair.common.validate(e, u)
                y = grades(sim, p, u, e["deadline"])
                assert y[0, :, index[0]].tolist() == [info["paths"][path]["powers"] for path in PATHS[:3]]
                if k == 0 and len(index) > 1:
                    for j, name in enumerate(("powers", "high")):
                        check = prior["rows"][i]["batches"]["start"][name] + extended["rows"][i]["batches"]["start"][name]
                        np.testing.assert_array_equal(y[j, 0, index[1:]], check)
                rows.append(dict(cut=k, scores=y.tolist(), seed=case["seed"], index=index.tolist(),
                                 classes=readouts(info, k, means.get(k))))
                if not possible(y[0]):
                    cache.append((rows[-1], p, u, e["deadline"]))
            if i % 6 == 5:
                print(i+1, replay.cpu(), flush=True)
        for row, p, u, deadline in cache:
            if sum(a["cut"] == row["cut"] for a, *_ in cache) < 2:
                continue
            floor = np.array(row["scores"])
            for j in range(-6, 7):
                if j:
                    floor = np.minimum(floor, grades(sim, timing.desynchronize(p, j), u, deadline))
            row["floor"] = floor.tolist()
    return dict(rows=rows, donors=ids, pins={str(f): digest(f) for f in files})


def main():
    from . import between_reads as replay
    data = collect()
    if MENU.exists():
        assert read(MENU) == data
    else:
        with MENU.open("xb") as f:
            f.write(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    score = summarize(data["rows"])
    if SUMMARY.exists():
        assert json.loads(SUMMARY.read_bytes()) == score
    else:
        with SUMMARY.open("x") as f:
            json.dump(score, f, indent=2)
            f.write("\n")
    for k, part in score.items():
        for name in ("45", "50"):
            print(k, name, {key: v for key, v in part[name].items() if key != "records"})
    print("CPU seconds", replay.cpu())


if __name__ == "__main__":
    main()
