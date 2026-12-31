"""After-result scoring only. Which altered receipt changed which lift?"""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .motion_school122_verify import c, lift, sim, panel, fit, physics, active, read

ROOT = panel.ROOT


def account(p, row):
    world = physics.Field(p)
    for line in row["record"]["exchanges"]:
        if line.get("wrote") or line.get("retained"):
            world.read(line["sampled"])
            pitch = active.base.counts(line["issued"][:5], row["record"]["home"])[1:4]
            world.receive(line["ack"], pitch)
    score = sim.grade(world, row["record"], row["until"])
    assert row["dense_hash"] == score["dense_hash"]
    full = world.samples[1:1+row["markers"]]
    clipped = full
    if row["end"] == "Timing discontinuity":
        # Exclude the unknown interval after the final confirmed receipt.
        clipped = full[full[:, 0] <= line["ack"]]
    hits = c.contacts(full)
    heights = lift.common_heights(full, c)
    graded = lift.streak(hits, heights, .045)
    assert graded == row["power"]
    cut = lift.streak(c.contacts(clipped), lift.common_heights(clipped, c), .045)
    return dict(grade=graded, cut=cut, contacts=[
        dict(at=v[3], speed=v[0], clearance=h[1]) for v, h in zip(hits[:5], heights[:5], strict=True)])


def compare(mode, checks, files):
    totals = {k: [] for k in ("earlier", "table", "calibrated")}
    changed = []
    for i in range(8):
        blob = read(mode, i, checks)
        p, _, _ = panel.room(mode, i)
        files.add(panel.path(mode, i))
        for j, scene in enumerate(blob["trials"]):
            paths, metrics = {}, {}
            for role in totals:
                row = scene["paths"][scene["roles"][role]["index"]]
                paths[role] = row["record"]["exchanges"]
                metrics[role] = account(p[j], row)
                totals[role].append(metrics[role]["cut"])
            baseline = metrics["earlier"]
            for role in ("table", "calibrated"):
                if metrics[role]["grade"] == baseline["grade"]:
                    continue
                for x, y in zip(paths[role], paths["earlier"]):
                    if x["issued"] != y["issued"]:
                        assert x["q"] == y["q"] and x["ref"] == y["ref"]
                        break
                else:
                    raise AssertionError("different outcome on identical issues")
                def later(label):
                    return next((q["sampled"] for q, w in zip(paths[label], paths["earlier"])
                                 if q["sampled"] == w["sampled"] and q["q"] != w["q"]), None)
                changed.append(dict(i=i, j=j, role=role, original=baseline, learned=metrics[role],
                                    ack=x["ack"], sample=x["sampled"], measured=later(role),
                                    choice=scene["roles"][role]["choice"]))
    return dict(cut={k: [sum(r >= n for r in v) for n in (1, 2, 3, 4)] for k, v in totals.items()},
                changed=changed)


def main():
    t = process_time()
    files = {Path(__file__), Path(__file__).with_name("motion_school122_verify.py")}
    checks = panel.pins()
    result = {k: compare(k, checks, files) for k in ("desk", "delayed")}
    fit.write(ROOT/"impact.json", dict(**result, files=fit.pin(files), cpu=process_time()-t))
    print({k: v["cut"] for k, v in result.items()})


if __name__ == "__main__":
    main()
