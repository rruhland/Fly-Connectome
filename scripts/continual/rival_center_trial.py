"""CL2004. Verify the travel-constrained drive and freeze before transfer."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_center_pilot as pilot, rival_center_support as support
from . import rival_center_motion as motion
from .rival_center_pilot import native, history, policy, ROOT

DEV = ROOT/"development.json.gz"
LOCK = ROOT/"selection.json"
TRANSFER = ROOT/"transfer.json.gz"


def checked(path, files):
    archive = native.read(path)
    if native.pins(archive["pins"]) != archive["pins"]:
        raise ValueError(f"Source changed for {path}")
    files.update({path, *map(Path, archive["pins"])})
    return archive


def select(counts):
    return max(motion.ROLES, key=lambda k: tuple(counts[k][v] for v in ("stable", "legal", "hit")))


def freeze():
    files = set()
    trial = checked(DEV, files)
    counts = pilot.summarize(trial["rows"])
    role = select(counts)
    result = dict(role=role, counts=counts, pins=native.pins(files), cpu=native.cpu())
    with LOCK.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(role, counts, flush=True)


def chosen(files):
    trial = checked(DEV, files)
    lock = json.loads(LOCK.read_bytes())
    if lock["pins"] != native.pins(files) or lock["role"] != select(pilot.summarize(trial["rows"])):
        raise ValueError("Selection changed")
    files.add(LOCK)
    return lock["role"]


def cases(panel, files):
    if panel == "joint":
        from . import rival_rise_capture as capture
        files.update({Path(capture.__file__), Path(capture.cap.__file__)})
        for _, state, p, t, m, _ in capture.cases(0, files):
            yield state, p, t, m
    else:
        assert panel in ("settle", "high")
        source = history.cases(files) if panel == "settle" else history.witness.cases("high", files)
        for (_, _, state), p, t, m, _ in source:
            if m["j"]:
                yield state, p, t, m


def guard(court, state, result):
    # Check the isolated arm against the same limits up to the native meeting.
    g = result["grades"][0]
    count = min(len(result["q"]), 46)
    if g["hit"]:
        count = min(count, int(np.ceil(60.*g["approach"][0])))
    assert count > 0
    _, reason, q = court.advance(state, state, np.asarray(result["tape"])[:count])
    if not reason:
        np.testing.assert_allclose(q[:count], result["q"][:count], rtol=0., atol=1.e-7)
    return dict(count=count, reason=reason)


def compare(court, bank, files, panel, roles, archive):
    rows = []
    for state, p, t, m in cases(panel, files):
        label = m["trial"].get("branch", "wait")
        if label not in ("wait", "rejoin"):
            continue
        index = [m["i"], m["p"], m["j"]]
        f = m["r"]["choice"]["f"]
        old = archive.pop(tuple(index)) if panel == "settle" else None
        if old:
            assert (label, f) == (old["branch"], old["f"])
        if old and not policy.enabled(f, label):
            assert list(old["results"]) == ["stock"]
            continue
        actors = {"stock": native.fixed(pilot.baseline(p, t, m))}
        if policy.enabled(f, label):
            for role in roles:
                drive = motion.Drive(bank, court.limits, f, p["obs"][t-1][2], role)
                actors[role] = pilot.Issue(drive, p["obs"][t:t+46])
        results = court.run(state, actors)
        pilot.check(court, state, results, p, t, m)
        if old:
            assert results["stock"] == old["results"]["stock"]
        guards = {k: guard(court, state, row) for k, row in results.items() if k != "stock"}
        revisions = {k: a.drive.revision for k, a in actors.items() if k != "stock"}
        rows.append(dict(panel=panel, index=index, branch=label, f=f, results=results,
                         revisions=revisions, guards=guards))
        if revisions:
            print(panel, index, {k: [int(g["hit"])+int(g["win"]) for g in r["grades"]]
                                 for k, r in results.items()}, guards, flush=True)
    assert not archive
    print(panel, pilot.summarize(rows), native.cpu(), flush=True)
    return rows


def run(transfer):
    dest = TRANSFER if transfer else DEV
    assert not dest.exists()
    files = set()
    roles = (chosen(files),) if transfer else motion.ROLES
    files.update(pilot.sources() | {Path(__file__), Path(motion.__file__)})
    bank = support.load(files)
    archive = {} if transfer else {tuple(r["index"]): r for r in checked(pilot.TRIAL, files)["rows"]}
    panels = ("high", "joint") if transfer else ("settle",)
    rows = []
    with native.court(files) as court:
        for panel in panels:
            rows.extend(compare(court, bank, files, panel, roles, archive))
        if not transfer:
            assert len(rows) == 7
    native.store(dest, files, rows=rows, checks=court.checks, roles=roles)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] in ("transfer", "development"):
        run(sys.argv[1] == "transfer")
    else:
        raise ValueError(sys.argv)
