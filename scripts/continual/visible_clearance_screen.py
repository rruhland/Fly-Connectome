"""CL1853. Grade earlier-different-release pairs after public extraction."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess

import numpy as np

from . import visible_clearance as reader, bounce_effect_audit as audit
from .bounce_effect_screen import films, action, pair, base

ROOT = Path("artifacts/cl1853_visible_clearance")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "abd03bf537237eb5ee6c340933d99658919d112868b6dc17a47e225f30b6ce07"
SOURCE = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"


def inputs():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    return [PLAN, Path(__file__), Path(reader.__file__), Path(audit.__file__),
            Path(audit.screen.__file__), *films.inputs(), *pair.run.sources()]


def desk():
    data = subprocess.check_output(["git", "show", SOURCE])
    marks = {k: [] for k in range(51, 59)}
    for row in csv.DictReader(io.StringIO(data.decode())):
        read = float(row["read_ms"])
        if read >= 0 and int(row["id"]) in marks:
            value = row["gap_r"]
            marks[int(row["id"])].append(reader.Mark(float(row["frame_ms"]), read, 0.,
                                                      float(value) if value else None))
    return {k: reader.readings(v) for k, v in marks.items()}, {SOURCE: sha256(data).hexdigest()}


def available(row):
    return (reader.ready(row["local_body"], np.asarray(row["prefix"]["origin"][1:4])/action.STEP),
            reader.readings(reader.observe(row["detections"])))


def check_jitter(marks, ref, rng):
    times = np.cumsum(rng.uniform(21., 49., len(marks)))
    delayed = [reader.Mark(t, 65.*np.ceil(t/65.), d.ball, d.face) for t, d in zip(times, marks, strict=True)]
    trial = reader.readings(delayed)
    assert all(trial[k] == v for k, v in ref.items() if k != "fixed")


def grade(row, p, simulate):
    tape = np.array([t["issued"] for t in row["trace"][16:]])/action.STEP
    np.testing.assert_array_equal(tape, np.rint(tape))
    hits, paths = simulate(p, tape[None])
    expected = np.asarray(films.old.archive.sim.values(row["contacts"])).reshape(-1, 5)
    np.testing.assert_allclose(hits[0, hits[0, :, 3] > 0, :5], expected, atol=1.e-7, rtol=0.)
    stop = next((t["obs"]["now"] for t in row["trace"] if t["stopped"]), float("inf"))
    if not any(t["started"] for t in row["trace"]):
        return
    event = audit.physics(hits[0], paths[0], p[109], stop)
    if event is not None:
        return event["peak"]


def metrics(y):
    if not y:
        return dict(n=0)
    target, estimate = np.asarray(y).T
    good = target*estimate > 0
    return dict(n=len(y), mae=abs(estimate-target).mean(), zero=abs(target).mean(),
                median=np.median(abs(estimate-target)), correct=good.sum(), fraction=good.mean())


def changes(rows, method, require=()):
    delta = []
    for a, b in zip(rows, rows[1:]):
        if a["group"] != b["group"]:
            continue
        if any(x["peak"] is None or any(x["optical"][k] is None for k in (method, *require)) for x in (a, b)):
            continue
        delta.append((b["peak"]-a["peak"], b["optical"][method]-a["optical"][method]))
    return dict(all=metrics(delta), large=metrics([t for t in delta if abs(t[0]) > 5]),
                small=metrics([t for t in delta if abs(t[0]) <= 5]))


def summary(rows):
    eligible = [t for t in rows if t["peak"] is not None]
    return dict(n=len(rows), targets=len(eligible), marks=sum(r["optical"]["peak"] is not None for r in rows),
                both=sum(r["optical"]["peak"] is not None for r in eligible),
                pairs=sum(a["group"] == b["group"] for a, b in zip(rows, rows[1:])),
                shadow=sum(r["shadow"] == "governed" for r in rows),
                changes={k: changes(rows, k) for k in reader.METHODS},
                aligned={k: changes(rows, k, ("peak",)) for k in ("fixed", "shift")})


def gate(stats, holds):
    all_scores = stats["all"]
    active = all_scores["changes"]["peak"]
    matched = all_scores["aligned"]["fixed"]["all"]
    assert active["all"]["n"] == matched["n"]
    advance = (active["all"]["n"] >= 30 and active["large"].get("fraction", 0) >= .85
               and active["all"]["mae"] < min(matched["mae"], active["all"]["zero"])
               and all(x["peak"] is None for x in holds) and stats["original"]["shadow"] >= 6)
    robust = all(all_scores["changes"][k]["large"].get("fraction", 0) >= .7 for k in reader.MASKS)
    return bool(advance), bool(robust)


def main():
    files = inputs()
    recorded, pins = desk()
    rows, panels, holds = [], {}, []
    rng = np.random.default_rng(1853001)
    with audit.runtime() as simulate:
        for panel, (_, width) in films.SIZE.items():
            cases, _ = films.records(panel, files)
            batch = []
            for i, params in enumerate(cases):
                if not i % width:
                    bank = []
                row = action.read(panel, i, files)
                assert params["seed"] == row["seed"]
                key, optical = available(row)
                choice, _ = reader.choose("peak", key, bank)
                bank.append((key, optical))
                check_jitter(reader.observe(row["detections"]), optical, rng)
                peak = grade(row, np.asarray(params["params"]), simulate)
                batch.append(dict(index=i, seed=row["seed"], group=f"{panel}-{i//width}",
                                  optical=optical, peak=peak, shadow=choice))
            rows.extend(batch)
            panels[panel] = summary(batch)
    for i in range(48, 52):
        row = action.read("original", i, files)
        assert not any(t["started"] for t in row["trace"])
        holds.append(available(row)[1])
    panels["all"] = summary(rows)
    advance, robust = gate(panels, holds)
    print(advance, robust, [s["shadow"] for s in panels.values()], panels["all"], flush=True)
    base.write(ROOT/"screen.json.gz", dict(rows=rows, desk=recorded, panels=panels, holds=holds,
               advance=advance, robust=robust, pins=films.src.pins(files)|pins, cpu=pair.cpu()))


if __name__ == "__main__":
    main()
