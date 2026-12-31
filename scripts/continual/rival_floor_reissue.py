"""CL2010. Verify pressure integration using only recorded public packets and joint replay."""
import json
from pathlib import Path
import sys

import numpy as np

from . import rival_floor_live as live, rival_pressure_aim as aim
from . import rival_random as job
from .rival_floor_transfer import ROOT, PRESSURE, native, metrics, history

OUT = ROOT/"reissue.json"


def replay(who, g, i, records):
    # Preserve the archived camera stream, including actual cues and recovery.
    # During a locally changed drive only, substitute that arm's measured
    # joints and integrate its references from the commands actually sent.
    changed = {}
    for p, j, leg, _, offset, _, ticks in history.witness.windows(g):
        key = (i, j, leg)
        if key not in records:
            continue
        row = records.pop(key)
        result = row["results"]["rim"]
        n = min(row["count"], len(result["q"]))
        for k in range(row["count"]):
            # A local terminal can precede the end of the original drive.
            # Exercise the remainder on recorded joints only, with no claim
            # of native parity after the final measured local sample.
            tick = ticks[-1]+k
            q = result["q"][k] if k < n else p["obs"][tick-offset][2]
            changed[tick] = (k, q, result["tape"][k] if k < n else None)
    views = dict(g["samples"])
    verified = tail = 0
    peak = 0.
    total = 0
    for p in g["points"]:
        who.point()
        for (receipt, x, q, ref), stock in zip(p["obs"], p["actions"], strict=True):
            t = who.ordinary.phase
            target = stock[:5]
            if t in changed:
                k, q, target = changed.pop(t)
                if k == 0:
                    position = np.array(ref)[:5]
                    parity = live.hold.controller(who.optical, who.limits, who.previous_q, "rim")
                ref = position
                expected = parity.issue(q, ref, stock)
                if target is None:
                    tail += 1
                    target = expected
                else:
                    np.testing.assert_allclose(expected, target, atol=1.e-9, rtol=0.)
                    verified += 1
            answer = who.step(receipt, x, np.asarray(q), np.asarray(ref), views.pop(t, None))
            error = float(np.max(abs(answer-target)))
            assert error < 1.e-9, (i, t, error, answer, target)
            peak = max(peak, error)
            total += 1
            if t+1 in changed and changed[t+1][0] > 0:
                step, lo, hi = who.limits
                for _ in range(8):
                    position = np.clip(position+step*answer/8., lo, hi)
    assert not changed and not views
    assert who.trials == g["trials"] and who.samples == g["samples"]
    assert who.ordinary.requests == g["requests"]
    return dict(total=total, corrected_window=verified, tail=tail, peak=peak)


def run():
    from . import intercept_games as study
    files = {Path(__file__), aim.PRACTICE, Path(aim.__file__), Path(study.__file__),
             Path(job.__file__), Path(job.guard.__file__)}
    optical = live.library(files)
    models = live.pressure.base.library(files, "settle")
    with np.load(aim.PRACTICE) as data:
        acquired = models, aim.train(data), "learned"
    panels = {}
    with study.context(), job.guard.supported():
        for panel in ("next", "earlier"):
            data = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
            records = {tuple(r["index"]): r for r in data["rows"]}
            player = job.player("original", None)
            rows = []
            for i in range(24):
                old = native.read(PRESSURE/f"{panel}-{i}.json.gz")
                actor = live.Controller(player, acquired, optical)
                assert old["before"] == job.state(player)
                actor.begin((-1, 1)[i % 2])
                rows.append(replay(actor, old["game"], i, records))
                assert old["after"] == job.state(player)
            assert not records
            panels[panel] = rows
            print(panel, sum(r["total"] for r in rows), sum(r["corrected_window"] for r in rows),
                  max(r["peak"] for r in rows), native.cpu(), flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels, pins=native.pins(files), cpu=native.cpu()), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run()
