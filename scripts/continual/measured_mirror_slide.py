"""CL1950. Check the meaning of the retrospectively inferred pitch correction."""
import argparse
from hashlib import sha256
from itertools import product
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import measured_mirror_score as score
from .measured_mirror_score import ROOT, model, dumps

PLAN = "248936aaec9dcac0737b7f031b94cdf01aefa3c85ce33783b61b63e173e481c4"
GRID = "e18ef71c5b2c2bb628aa416ddcb8c906599ec887533df847670822be865774b3"
SPINS = (None, 0., -25., 25.)


def inputs():
    base = ROOT / "summary.json"
    summary = json.loads(base.read_bytes())
    plan = ROOT / "DIRECTION.md"
    grid = ROOT / "grid.json.gz"
    source = Path("scripts/continual/sliding_drop.py")
    if (summary["pins"] != score.pins() or sha256(plan.read_bytes()).hexdigest() != PLAN
            or sha256(grid.read_bytes()).hexdigest() != GRID
            or source.read_bytes() != score.git(f"{score.ORIGINAL}:{source}")):
        raise ValueError("Experiment changed")
    paths = (plan, grid, base, source, Path(__file__).resolve().relative_to(Path.cwd()))
    pins = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
    return summary, json.loads(gzip.decompress(grid.read_bytes())), pins


def timing(summary):
    windows = {w["id"]: w for w in summary["windows"]}
    return [dict(id=r["id"], enlarged=windows[r["id"]]["approach_enlarged"],
                 lead_ms=r["hit_ms"][0] - windows[r["id"]]["approach_available_ms"])
            for r in summary["scores"]["measured"]["nominal"]]


def challenge(record, images, old):
    for tilt, flex in product(score.TILTS, [False, True]):
        blade = model.blade_path(record.motion, tilt_deg=tilt, flex=flex)
        for age in score.AGES:
            state = score.incoming(images, age, 1.)
            for spin in SPINS:
                contact = {} if spin is None else dict(spin_rad_s=[spin, 0., 0.], friction=.19)
                data = score.compare(images, state, blade, age, 1., .54, detail=True, **contact)
                first = data.get("hits", [None])[0]
                if spin is None:
                    original = old[(record.key, age, tilt, flex)]
                    if any(dumps(data[k]) != dumps(original[k]) for k in data if k in original):
                        raise ValueError("Unchanged comparison failed")
                    reference = first
                else:
                    if (reference is None) != (first is None):
                        raise ValueError("First contact support changed")
                    if reference is not None:
                        for k in ("time", "speed", "radius", "z"):
                            if first[k] != reference[k]:
                                raise ValueError("First collision changed")
                yield dict(id=record.key, tilt=tilt, flex=flex, age=age, spin=spin, **data)


def matched(a, b):
    def points(items):
        return {(r["id"], m["frame_ms"]): m for r in items for m in r.get("points", [])}
    left, right = points(a), points(b)
    keys = sorted(left.keys() & right.keys())
    x, y, measured = (np.array([p[k][name] for k in keys]) for p, name in
                      ((left, "simulated"), (right, "simulated"), (left, "observed")))
    return dict(n=len(keys), left=np.mean(abs(x-measured), axis=0),
                right=np.mean(abs(y-measured), axis=0), difference=np.mean(abs(x-y), axis=0))


def evaluate():
    summary, grid, pins = inputs()
    old = {(r["id"], a, t, b): r for r in grid for a, s, t, b, law in [r["spec"]]
           if r["role"] == "measured" and s == 1. and law == .54}
    streams = dict(score.images())
    rows = [y for r in score.motors() if r.key in streams
            for y in challenge(r, streams[r.key], old)]
    settings = {}
    for tilt, bend, spin, age in product(score.TILTS, (False, True), SPINS, score.AGES):
        group = [r for r in rows if (r["tilt"], r["flex"], r["spin"], r["age"]) == (tilt, bend, spin, age)]
        settings[(tilt, bend, spin, age)] = group
    rigid = settings[(0., False, None, 40)]
    tilt = settings[(4., False, None, 40)]
    spin = settings[(0., False, -25., 40)]
    return dict(pins=pins, timing=timing(summary), trials=len(rows),
                settings=[dict(tilt=t, flex=f, spin=s, age=a, **score.tally(group))
                          for (t, f, s, a), group in settings.items()],
                matched=dict(rigid_tilt=matched(rigid, tilt), rigid_spin=matched(rigid, spin),
                             tilt_spin=matched(tilt, spin)),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the complete report")
    args = parser.parse_args()
    data = dumps(evaluate())
    if args.json:
        sys.stdout.buffer.write(data)
    elif gzip.decompress((ROOT / "slide.json.gz").read_bytes()) != data:
        raise ValueError("Sliding check differs")
    else:
        print("Verified normal and sliding contact comparisons")


if __name__ == "__main__":
    main()
