"""Diagnostic only. Is an effective alternative even available on old CL2092 paths?"""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_school122_panel as panel
from .motion_school122_panel import fit, prior, active, body, ROOT, sim


def run(i):
    p, view, status = panel.room("desk", i)
    path = prior.ROOT/f"proxy-{i}.json.gz"
    historical = json.load(gzip.open(path))["groups"]["ready"]
    model = prior.settings()
    learner = panel.Session("calibrated")
    curve = active.Curve()
    results = []
    for j, seed in enumerate(p):
        old = historical[j]
        step = dict(room=i, offer=j, rank=learner.utility, selected=learner.choice, power=[], hashes=[])
        for index, w in enumerate(panel.weights()):
            proposal = body.install(model, w)
            row, _ = panel.simulate(seed, view(j), j, proposal, curve, status[j])
            if not index:
                assert all(row[k] == old[k] for k in row)
            assert row["start"] == old["start"]
            step["power"].append(row["power"])
            step["hashes"].append(row["dense_hash"])
        # No alternative may influence the next diagnostic. Learn only
        # from the actual older policy and all its acknowledged actions.
        replay = active.replay(old["record"], model, curve)
        sim.verify(replay)
        learner.next(replay)
        curve = replay.memory
        results.append(step)
    return path, results


def summarize(rows):
    score = np.array([r["power"] for r in rows])
    sel = score[np.arange(len(rows)), [r["selected"] for r in rows]]
    upper = score.max(axis=1)
    play = np.column_stack((score, sel, upper))
    result = dict(names=[*panel.NAMES, "calibrated", "hindsight"], totals=play.sum(axis=0).tolist())
    for n in range(1, 5):
        earned = play >= n
        est = earned[:, :1]
        result[str(n)] = dict(reached=earned.sum(axis=0).tolist(),
                              gains=(earned & ~est).sum(axis=0).tolist(),
                              losses=(~earned & est).sum(axis=0).tolist())
    return result


def main():
    started = process_time()
    data = []
    files = {Path(__file__), ROOT/"DIAGNOSTIC.md"}
    for i in range(8):
        path, history = run(i)
        data.extend(history)
        files.add(path)
        print("alternative", i, round(process_time()-started, 2), flush=True)
    summary = summarize(data)
    print(summary, flush=True)
    fit.write(ROOT/"alternatives.json", dict(summary=summary, paths=data, files=fit.pin(files),
                                            pins=panel.pins(), cpu=process_time()-started))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("require assertions")
    main()
