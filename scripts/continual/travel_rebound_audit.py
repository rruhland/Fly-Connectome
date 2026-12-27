"""CL1857. Descriptive slope and movement audit after reviewing the paired results."""
from pathlib import Path

import numpy as np

from . import travel_rebound_score as study
from .travel_rebound_score import ROOT, ROLES, pair, base, src, sessions, trial, quality

SPEED = (-np.inf, 0., 25., 40., 50., 60., 75., 100.)


def diagnostic(row, info):
    trace = row["trace"][16:]
    start = next((j for j, t in enumerate(trace) if t["started"]), None)
    stop = study.stop(row)
    if start is None:
        return np.zeros(len(SPEED), int), np.zeros(2, int)
    deadline = trace[stop]["obs"]["now"] if stop<len(trace) else np.inf
    assert row["contacts"]==info["contacts"]
    marks = row["contacts"][1:]
    counts = [sum(np.cumprod([z["rise"]>=.045 and z["time"]<deadline and z["speed"]>v/1000.
                              for z in marks])) for v in SPEED]
    assert counts[SPEED.index(50.)]==info["n"]
    turns = [quality.data.fit.turns(np.array([t[k] for t in trace[start-1:stop+1]])[None])[0]
             for k in ("measured","issued")]
    return np.asarray(counts, int), np.asarray(turns, int)


def main():
    path = ROOT/"results.json.gz"
    result = pair.read(path)
    files = [path, Path(__file__), Path(study.__file__), Path(quality.data.fit.__file__)]
    counts = np.zeros((2, len(SPEED)), int)
    turns = np.zeros((2, 2), int)
    delta = []
    for name, panel in result["panels"].items():
        for r in panel["rows"]:
            i = r["i"]
            for j, role in enumerate(ROLES):
                p = trial.path(name, i) if j and r["chosen"] else sessions.source(name, i, "reset")
                files.append(p)
                d, = pair.read(p)
                n, rapid = diagnostic(d, r[role])
                counts[j] += n
                turns[j] += rapid
            if r["first"] is not None:
                delta.append([r["carry"][k]-r["ordinary"][k] for k in ("peak", "image")])
    x, y = np.asarray(delta).T
    info = dict(smaller=int((x<0).sum()), median=np.median(x), constant=np.mean(abs(x-np.median(x))),
                shuffle=np.mean(abs(x[:, None]-y)), corr=np.corrcoef(x,y)[0, 1])
    base.write(ROOT/"audit.json.gz", dict(threshold=["any", *SPEED[1:]], turns=turns,
               counts=counts, gap=info, cpu=pair.cpu(), pins=src.pins(files)))
    print(counts, turns, info)


if __name__=="__main__":
    main()
