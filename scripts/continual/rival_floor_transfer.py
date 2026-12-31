"""CL2010. Repeat the frozen correction on the other three historical panels."""
from pathlib import Path
import json
import sys

from . import rival_floor_dev as dev
from .rival_floor_dev import ROOT, history, metrics, native, pilot

PANELS = ("settle", "next", "earlier")
PRESSURE = ROOT.parent/"cl2000_rival_pressure"
CONFIRM = ROOT.parent/"cl1993_rival_confirm"


def selected(files):
    sources = set()
    rows = metrics.trial.checked(dev.DEV, sources)["rows"]
    record = json.loads(dev.SELECTION.read_bytes())
    assert native.pins(sources) == record["pins"]
    scores = {k: dev.rank(rows, k) for k in dev.ROLES}
    assert record["scores"] == scores and record["role"] == max(dev.ROLES, key=scores.get)
    files.update(sources | {dev.SELECTION})
    return record["role"]


def inputs(panel):
    if panel == "development":
        return history.ROOT, "settle", pilot.EARLIER
    if panel == "settle":
        return CONFIRM, panel, pilot.EARLIER.with_name("settle.json")
    if panel not in PANELS:
        raise ValueError(panel)
    return PRESSURE, panel, PRESSURE/f"clearance-{panel}.json"


def inspect(panel, files):
    base, name, path = inputs(panel)
    subjects = [base/f"{name}-{i}.json.gz" for i in range(24)]
    proof = json.loads(path.read_bytes())
    assert proof["pins"] == native.pins(proof["pins"])
    files.update([path, *map(Path, proof["pins"])])
    # Pair read-only geometry evidence with the original local interval. This
    # only adds mandatory diagnostic replays, never parameters to the actor.
    roster = history.witness.examples(subjects, base/f"{name}.json", base/f"cuts-{name}.npz", files)
    for sample in roster:
        _, p, t, m, _ = sample
        if not m["j"] or m["trial"].get("branch") not in ("low", "wide"):
            continue
        i, point = m["i"], m["p"]
        assert i == proof["rows"][i]["i"]
        n = pilot.tape(p, t, m)[1]
        events = proof["rows"][i]["points"][point]["overlap"]
        touched = [e for e in events if e["start"] <= 8*(t+n) and e["end"] >= 8*t]
        for e in touched:
            events.remove(e)
        yield sample, touched
    remaining = [(g["i"], e) for g in proof["rows"] for p in g["points"] for e in p["overlap"]]
    assert not remaining, remaining


def stream(panel, files, known):
    for sample, overlaps in inspect(panel, files):
        if overlaps:
            m = sample[3]
            known.add((m["i"], m["p"], m["j"]))
        yield sample


def run(panel):
    assert __debug__ and panel in PANELS
    files = {Path(__file__)}
    role = selected(files)
    model = dev.sources(files)
    known = set()
    with native.court(files) as court:
        rows, skipped = dev.scan(court, stream(panel, files, known), model, (role,), {}, known)
        print(panel, len(rows), len(skipped), sorted(known), court.checks, flush=True)
    native.store(ROOT/f"{panel}.json.gz", files, rows=rows, skipped=skipped, checks=court.checks,
                 role=role, known=sorted(known))


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run(sys.argv[1])
