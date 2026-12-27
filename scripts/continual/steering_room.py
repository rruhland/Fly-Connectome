"""CL1721. How much can bounded joints steer at matched lift? Offline only."""
from itertools import product
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import repeat_cause as cause, sliding_impact as fork
from .delay_readout import fit, run, motion, motor, ref, timing, episodes, sources

ROOT = Path("artifacts/cl1721_steering_room")
KINDS = ("activation", "rise", "two")
MENU = [(kind, lag, length, effort, vector)
        for kind, lag, length, effort, vector in product(
            KINDS, (0, 2), (2, 4), (3, 8, 22), product((-1, 0, 1), repeat=3)) if any(vector)]


def cues(frames):
    first = None
    for i, f in enumerate(frames):
        for p in f["obs"]["samples"]:
            if p is None:
                continue
            if first is None:
                if p["vz"] > 0:
                    first = (i, p["t"])
            elif p["t"] > first[1]:
                return [0, first[0], i]
    return [0, first[0] if first else len(frames), len(frames)]


def proposals(x, starts):
    out = np.repeat(x[None], len(MENU)+1, axis=0)
    for j, (kind, lag, length, effort, vector) in enumerate(MENU, 1):
        lo = starts[KINDS.index(kind)] + lag
        out[j, lo:lo+length, 2::11] += effort*np.array(vector)
    return out


def measures(h, end):
    # The diagnostic kernel writes velocity instead of radius. Only output changes.
    speed, rise, vy, time, _ = h[:, 1, :].T
    n = cause.counts(h, end)
    match = (n >= 1) & (speed >= speed[0]-.010) & (rise >= rise[0]-.003)
    return n, cause.counts(h, end, 50), match, vy, np.c_[speed, rise, time]


def evaluate(play, sim, case, state, rec, audit, arm):
    e, p, x, _, _ = case
    starts = cues(e["frames"])
    states = np.repeat(state, len(MENU)+1, axis=0)
    u, q = play(p, e, proposals(x, starts), states)
    state[:] = states[:1]
    motor.check_commands(e, u)
    np.testing.assert_array_equal(u[0, :, 1:4], rec["pitch"][0])
    assert audit["actor"] == "prior" and audit["arm"] == arm
    assert e["r"]["seed"] == rec["seed"] == audit["seed"]
    for k, start in enumerate(starts):
        idx = [i for i, m in enumerate(MENU, 1) if m[0] == KINDS[k]]
        stop = (e["r"]["start"] or len(u[0])) + start
        assert np.all(u[idx, :stop] == u[0, :stop])
    y = [sim(timing.desynchronize(p, t), u) for t in (0, -6, 6)]
    n, high, match, vy, hit = measures(y[0], e["deadline"])
    floor = np.minimum.reduce([n, *[cause.counts(h, e["deadline"]) for h in y[1:]]])
    for k, a in zip(("hits", "high", "floor"), (n, high, floor), strict=True):
        assert a[0] == rec[k][0]
    turns, issued, tail = (motion.motion(e, q, u)[1:] if e["frames"]
                           else [np.zeros(len(u))]*3)
    quiet = (turns <= turns[0]) & (issued <= issued[0]) & (tail <= tail[0]+.20)
    return dict(seed=rec["seed"], arm=arm, group=rec["group"], level=p[109],
                recover=n[0].item() == 1 and audit["scores"]["y"]["hits"] >= 2,
                starts=starts, hit=hit[0].tolist(), hits=n.tolist(), high=high.tolist(),
                floor=floor.tolist(), matched=match.tolist(), quiet=quiet.tolist(),
                vy=vy.tolist(), turns=turns.tolist(), issued=issued.tolist(), tail=tail.tolist())


def summarize(rows, kind):
    cols = [0]+[i for i, m in enumerate(MENU, 1) if m[0] == kind]
    def take(k):
        return np.array([r[k] for r in rows])[:, cols]
    n, high, floor, match, quiet, vy, turns, issued, tail = map(
        take, ("hits", "high", "floor", "matched", "quiet", "vy", "turns", "issued", "tail"))
    potential = np.array([r["recover"] for r in rows])
    best = {}
    for key, gate in (("any", np.ones_like(match)), ("equal", match), ("quiet", match & quiet)):
        def envelope(hit):
            return np.maximum(hit[:, 0], np.max(hit*gate, axis=1))
        best[key] = {metric: [int((envelope(hit) >= j).sum()) for j in (1, 2, 3, 4)]
                     for metric, hit in (("hits", n), ("high", high), ("floor", floor))}
        best[key]["rescued"] = [int((envelope(hit)[potential] >= 2).sum()) for hit in (n, high, floor)]
        if key != "any":
            # Maximum directed change, and reduction in absolute magnitude.
            for k, amount in (("directed", (vy[:, :1]-vy)*np.sign(vy[:, :1])),
                              ("smaller", abs(vy[:, :1])-abs(vy))):
                best[key][k] = (1000*(amount*gate).max(1)[potential]).tolist()
    j = int(np.argmax(n.sum(0)))
    d = n[:, j]-n[:, 0]
    top = dict(index=cols[j], gain=int(d.clip(min=0).sum()), loss=int(-d.clip(max=0).sum()),
               totals=[[float(a.sum()) for a in m[:, [0, j]].T]
                       for m in (n, high, floor, turns, issued, tail)])
    return dict(envelopes=best, single=top)


def main():
    inputs = [*sources(), Path(__file__), Path(cause.__file__), ROOT/"PROTOCOL.md",
              cause.TAPES, cause.ROOT/"results.json.gz"]
    tapes, audits = [cause.read(p) for p in inputs[-2:]]
    for data in (tapes, audits):
        assert cause.pins(map(Path, data["pins"])) == data["pins"]
    rows = []
    code = fork.source()
    assert code.count("hit[2]=r;") == 1
    with (run.runtime() as play, patch.object(fork, "source", return_value=code.replace(
          "hit[2]=r;", "hit[2]=v[1];")), fork.runtime() as sim):
        for g, a, cases in episodes(inputs, True):
            if a < 0:
                continue
            state = run.start(1)
            for c in cases:
                j = len(rows)
                rows.append(evaluate(play, sim, c, state, tapes["data"]["switch"][j],
                                     audits["rows"]["switch"][j*4], a))
            print(g, a, ref.job.cpu(), flush=True)
    stats = {strength: {k: summarize([r for r in rows if (r["level"] > .7) == live], k)
                         for k in KINDS} for live, strength in enumerate(("weak", "lively"))}
    data = dict(rows=rows, stats=stats, menu=[None, *MENU], cpu=ref.job.cpu(), pins=cause.pins(inputs))
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
