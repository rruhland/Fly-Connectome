"""Audit TT817 supply before impact without replacing actual contact scores.

Recover the uninterrupted flight between measured table separation and
the last step BEFORE blade impact or termination. Neither post-contact
continuations nor controller-specific estimates enter the coverage audit.
"""
from collections import Counter, defaultdict
from pathlib import Path
from time import process_time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from . import tt4_arena as court, tt29_rally_physics as physics
from . import tt272_reachable_coverage as grid, tt273_cell_opponent as patches
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt1015_incoming_coverage")
GROUPS = {
    "standard": ("tt905_confirmation/carry", range(48)),
    "practice": ("tt957_mixed_practice/early", range(24)),
    "prior": ("tt969_mixed_offset/prior", range(24)),
    "low": ("tt962_low_course/early", range(12, 24)),
}
DT = court.TIMESTEP / court.SOLVER_SUBSTEPS


def incoming(point):
    """Pair each delivery with its own preceding paddle and table departures."""
    events = point["events"]
    table = [e for e in events if e.get("collider") == "table" and e["kind"] == "separation"]
    far = [e for e in events if e.get("collider") == "rival_racket" and e["kind"] == "separation"]
    end = next(e for e in events if e["kind"] == "point")
    for d, grade in zip(point["placements"]["delivered"], rally_outcomes(events), strict=True):
        idx = d["leg"]
        q = point["placements"]["requested"][idx]
        bounce = d["near_bounce"]["time"]
        leave = next(e["time"] for e in far if d["far_contact"]["time"] <= e["time"] < bounce)
        stop = d["near_contact"] or end
        release = next(e for e in table if bounce <= e["time"] < stop["time"])
        purpose = "opening" if not idx else "ordinary"
        selected = purpose
        if "portfolio" in q:
            if q["selected_index"] is None or q["commit_time_s"] >= d["far_contact"]["time"]:
                raise ValueError("No physical pre-contact commitment")
            selected = q["portfolio"][q["selected_index"]]["sector"]
            if selected != q["selected_sector"]:
                raise ValueError("Partner commitment differs from its proposal")
            purpose = "high" if "cell" in q["portfolio"][0] else q["portfolio"][0]["sector"]
            if selected.startswith("cell:"):
                selected = "pooled_high"
        if grade["legal"] != d["near_landed"] or grade["reward"] is None:
            raise ValueError("Public award disagrees with delivery")
        yield dict(launch=point["card"]["id"], leg=idx, requested=purpose, selected=selected,
                   touch=d["near_contact"] and stop["ball"], paid=grade["legal"], answered=grade["powered"],
                   start=release, leave=leave, stop=stop)


def paths(rows):
    """Spherical free flight uses semi-implicit Euler and parallel spin decay."""
    if not rows:
        return
    initial = [r["start"] for r in rows]
    p, v, w = (np.asarray([s[k] for s in initial], dtype=float) for k in ("ball", "velocity", "spin"))
    lead = np.asarray([r["start"]["time"] - r["leave"] for r in rows])
    duration = np.asarray([r["stop"]["time"] - r["start"]["time"] for r in rows])
    steps = np.rint(duration / DT).astype(int)
    if min(steps) < 2 or not np.allclose(steps * DT, duration, atol=1e-8, rtol=0):
        raise ValueError("Flight duration is off the native clock")
    states = np.empty((len(rows), max(steps), 7))
    for j in range(max(steps)):
        states[:, j, 0] = lead + j * DT
        states[:, j, 1:4] = p
        states[:, j, 4:7] = v
        acceleration = -physics.DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v + physics.LIFT * np.cross(w, v)
        acceleration[:, 2] -= court.GRAVITY
        v += DT * acceleration
        p += DT * v
        w *= 1 - DT * court.SPIN_DECAY
    for row, block, n in zip(rows, states, steps, strict=True):
        path = block[:n]
        event = row["stop"]
        # The recorded event is after the contact impulse, so undo its position update.
        pos = np.array(event["ball"]) - DT * np.array(event["velocity"])
        dx = float(np.linalg.norm(pos - path[-1, 1:4]))
        dv = float(np.linalg.norm(event["incoming"] - path[-1, 4:7])) if "incoming" in event else None
        if max(dx, dv or 0.) > 1e-8:
            raise ValueError(f"Pre-impact state did not reproduce on {row['launch']} leg {row['leg']}: {dx}, {dv}")
        yield path, dx, dv


def witnesses(rows):
    atlas = patches.atlas()
    keys = list(atlas.all)
    bounds = np.asarray([patches.cell_bounds(k) for k in keys])
    for r, (path, dx, dv) in zip(rows, paths(rows), strict=True):
        xyz = path[:, 1:4]
        eligible = np.all((bounds[:, 0] <= xyz.max(axis=0)) & (bounds[:, 1] >= xyz.min(axis=0)), axis=1)
        proofs = [w for i in np.flatnonzero(eligible) if (w := atlas.screen(path, keys[i]))]
        support = None
        if r["touch"] is None and not proofs:
            # TT261 sectors also admit independently attained blade patches
            # near boundaries, and the core uses its separate TT256 atlas.
            support = patches.old.atlas().inner.screen(path)
            for sector in patches.stock.BOUNDS:
                if support is None:
                    support = patches.old.atlas().screen(path, sector)
        yield dict({k: v for k, v in r.items() if k not in ("start", "stop", "leave")},
                   proofs=proofs, extra_support=support, error_m=dx, velocity_error_mps=dv)


def audit(paths_by_start):
    for i, file in enumerate(paths_by_start):
        g = _read(file)
        entries = [dict(row, game=i, point=j) for j, pt in enumerate(g["points"]) for row in incoming(pt)]
        if sum(r["paid"] for r in entries) != g["returns"] or len(entries) != g["returns"] + 1 or not g["complete"]:
            raise ValueError("Incomplete streak or incorrect legal score")
        for first in range(0, len(entries), 128):
            yield from witnesses(entries[first:first+128])


def match(groups, support):
    """Upper bound on distinct sampled opportunities allowing one cell per ball."""
    index = {k: i for i, k in enumerate(sorted(support))}
    graph = np.zeros((len(groups), len(index)), dtype=bool)
    for i, keys in enumerate(groups):
        for key in keys & support:
            graph[i, index[key]] = True
    assignment = maximum_bipartite_matching(csr_matrix(graph), perm_type="row")
    return int((assignment >= 0).sum())


def touches(rows, poses):
    return grid.analyze(poses, [(r["game"], r["touch"], r["paid"]) for r in rows], grid.GRIDS[0])


def describe(rows, poses):
    actual = touches(rows, poses)
    support = {(r["ix"], r["iz"]) for r in actual["cells"] if r["supported"]}
    passed = [{tuple(w["cell"][:2]) for w in r["proofs"]} for r in rows]
    occupied = [{patches.cell(r["touch"])[:2]} if r["touch"] else set() for r in rows]
    union = [a | b for a, b in zip(passed, occupied, strict=True)]
    by_start = defaultdict(set)
    for r, keys in zip(rows, union, strict=True):
        for key in keys:
            by_start[key].add(r["game"])
    for c in actual["cells"]:
        k = c["ix"], c["iz"]
        c["possible_starts"] = len(by_start[k])
        c["timed_opportunities"] = sum(k in offered for offered in passed)
    return dict(
        deliveries=len(rows), paid=sum(r["paid"] for r in rows), answered=sum(r["answered"] for r in rows),
        no_touch=sum(r["touch"] is None for r in rows),
        with_timed_patch=sum(bool(r["proofs"]) for r in rows),
        no_reach_evidence=sum(not (r["touch"] or r["proofs"] or r["extra_support"]) for r in rows),
        timed_only_bound=match(passed, support), timed_or_actual_bound=match(union, support),
        max_position_error_m=max(r["error_m"] for r in rows),
        max_velocity_error_mps=max(r["velocity_error_mps"] or 0 for r in rows), actual=actual)


def sectors(rows):
    result = {}
    for k in sorted(set(r["selected"] for r in rows)):
        sub = [r for r in rows if r["selected"] == k]
        out = dict(n=len(sub), paid=sum(r["paid"] for r in sub), missed=sum(not r["touch"] for r in sub))
        for name, test in (("high", lambda p: p[2] >= 1.25), ("low", lambda p: p[2] < 1.),
                           ("left", lambda p: p[0] < -.30), ("right", lambda p: p[0] > .30)):
            out[name] = dict(timed=sum(any(test(w["state"][1:4]) for w in r["proofs"]) for r in sub),
                             touch=sum(bool(r["touch"] and test(r["touch"])) for r in sub))
        result[k] = out
    requested = {}
    for key in sorted(set(r["requested"] for r in rows)):
        requested[key] = dict(Counter(r["selected"] for r in rows if r["requested"] == key))
    return dict(requested=requested, selected=result)


def run():
    started = process_time()
    ROOT.mkdir(exist_ok=True)
    inputs = {k: [Path(f"artifacts/{prefix}-{i:02}.json.gz") for i in ids] for k, (prefix, ids) in GROUPS.items()}
    files = [Path(__file__), grid.POSES, grid.ROUTES, patches.stock.ROUTE_INDEX, *patches.OFFER_SOURCES,
             physics.FLIGHT_OUTPUT / "recorded-flight.json", *[Path(m.__file__) for m in
             (grid, patches, patches.stock, patches.old, court, physics)], *sum(inputs.values(), [])]
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    poses = grid.calibration()
    samples = {k: list(audit(paths)) for k, paths in inputs.items()}
    samples["mixed"] = samples["practice"] + [dict(r, game=24+r["game"]) for r in samples["prior"]]
    totals = {}
    for key, sample in samples.items():
        report = describe(sample, poses)
        totals[key] = dict(report, **sectors(sample))
        print(key, {k: v for k, v in report.items() if k != "actual"},
              {k: v for k, v in report["actual"].items() if k != "cells"}, flush=True)
    ledger = ROOT / "witnesses.json.gz"
    _write(ledger, {k: samples[k] for k in inputs})
    _write(ROOT / "summary.json", dict(pins=pins, totals=totals, ledger_sha256=_hash(ledger),
                                       cpu_s=process_time()-started))


if __name__ == "__main__":
    run()
