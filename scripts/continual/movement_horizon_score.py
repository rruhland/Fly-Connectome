"""Variable stop times, matched histories and pending movement errors on saved streams."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .body_practice_score import HZ, SCALE, differences, reversals

ROOT = Path("artifacts/cl1858_movement_horizon")
CANDIDATE = 2


def motion(position, cut, goal_rate):
    """Initial position precedes all writes. Hold begins after interval cut."""
    rates = np.diff(position, axis=0)
    jerk = np.diff(rates, n=2, axis=0)
    turns, rapid = reversals(rates[None])
    active = (abs(rates[:cut])*SCALE > 3.).any(-1)
    hold = position[cut:]
    span = np.maximum(hold-np.maximum(hold[0], hold[-1]),
                      np.minimum(hold[0], hold[-1])-hold)
    unsettled = (abs(hold-hold[-1]) > .5).any(-1)
    speed = np.sqrt((rates**2).sum(-1).mean(0))
    return dict(speed=speed*SCALE, turns=turns[0], rapid=rapid[0],
                jerk=np.sqrt((jerk**2).sum(-1).mean(0))*HZ**2 / np.maximum(1.e-10, speed),
                onset=np.where(active.any(0), active.argmax(0)+1, cut+1), silent=~active.any(0),
                velocity=abs(rates[:cut]-goal_rate[:cut, None]).mean((0, 2))*SCALE,
                travel=abs(np.diff(hold, axis=0)).sum(0).max(-1),
                remaining=abs(np.diff(hold[3:], axis=0)).sum(0).max(-1),
                overshoot=span.max((0, 2)),
                settle=(unsettled*np.arange(1, len(hold)+1)[:, None]).max(0)*1000./HZ)


def grade(row):
    u, q, y, goal = (np.asarray(row[k]) for k in ("u", "q", "actual", "target"))
    n = row["cut"]
    assert len(u) == n+15 and not u[n+1:].any()
    np.testing.assert_array_equal(np.floor(y+.5), q)
    err = abs(q[1:] - goal[:, None]).mean(-1)
    changed = (u != u[:, CANDIDATE, None]).any(-1)
    issued = np.concatenate((np.zeros_like(u[:1]), u.cumsum(0)), axis=0)
    target_rate = np.diff(goal, axis=0, prepend=0.)
    return dict(early=err[:5].mean(0), full=err.mean(0), active=err[:n].mean(0),
                hold=err[n:].mean(0), first=changed[0], changed=changed.any(0),
                early_changes=changed[:5].any(0), extra=u[n+1:].any((0, 2)),
                endpoint=abs(y[n::3]-goal[-1]).mean(-1).T,
                issued=motion(issued, n, target_rate), measured=motion(y, n, target_rate))


def windows(rows):
    j = np.array([r["j"] for r in rows])
    switch = np.array([r["schedule"].index("B") for r in rows])
    back = np.array([r["schedule"].index("BA")+1 for r in rows])
    repeat = np.array([i > 0 and r["schedule"][i] == r["schedule"][i-1]
                       for r, i in zip(rows, j, strict=True)])
    table = np.array([r["key"] != "other" for r in rows])
    cut = np.array([r["cut"] for r in rows])
    weak = np.array([r["peak"] <= 2 for r in rows])
    return dict(all=j >= 0, first=j == 0, second=j == 1, switch=j == switch, back=j == back,
                repeat=repeat, table=table, generic=~table, short=cut <= 10, long=cut > 10,
                weak=weak, strong=~weak, **{f"stop{n}": cut == n for n in np.unique(cut)})


def monitoring(rows, groups):
    """Only the last pre-interruption estimate is graded, from each actor's own stream."""
    result = {}
    for col, name in ((0, "cl1854"), (1, "full")):
        prediction = np.stack([r["monitor"][col][r["cut"]-1] for r in rows])
        result[name] = {}
        for key in ("actual", "q"):
            truth = np.stack([abs(np.diff(np.asarray(r[key])[r["cut"]:, col+1], axis=0)).sum(0)
                              for r in rows])
            error = prediction.max(2) - truth.max(1)[:, None]
            event = truth.max(1)[:, None] > 15.
            flag = prediction.max(2) > 15.
            masks = [groups != i for i in np.unique(groups)]
            means = np.stack([abs(error[m]).mean(0) for m in masks])
            result[name][key] = dict(mae=abs(error).mean(0), bias=error.mean(0),
                p90=np.quantile(abs(error), .9, axis=0), worst=abs(error).max(0),
                per_axis=abs(prediction-truth[:, None]).mean(0),
                omit_relative=(1.-means[:, :1]/np.maximum(1.e-10, means)).min(0),
                positives=int(event.sum()), missed=(event & ~flag).sum(0),
                false=(~event & flag).sum(0), mean=prediction.max(2).mean(0))
    return result


def summarize(rows):
    data = [grade(r) for r in rows]
    history = np.array([r["h"] for r in rows])
    fields = {k: np.stack([a[k] for a in data]) for k in data[0] if k not in ("issued", "measured")}
    signals = {s: {k: np.stack([a[s][k] for a in data]) for k in data[0][s]}
               for s in ("issued", "measured")}
    out = {}
    for label, use in windows(rows).items():
        if not use.any():
            continue
        passed = fields["full"][use] <= 2.
        win = passed[:, CANDIDATE, None]
        summary = dict(n=int(use.sum()), success=passed.sum(0), saves=(win & ~passed).sum(0),
                       losses=(~win & passed).sum(0))
        for k, v in fields.items():
            summary[k] = (v[use].sum(0) if v.dtype == bool else v[use].mean(0))
        for name, values in signals.items():
            summary[name] = {}
            for k, v in values.items():
                reduce = np.sum if k in ("turns", "rapid", "silent") else np.mean
                summary[name][k] = reduce(v[use], axis=0)
            for k in ("travel", "overshoot", "settle"):
                summary[name][k+"_max"] = values[k][use].max(0)
        for k, v in {**fields, "travel": signals["measured"]["travel"]}.items():
            if k in ("early", "full", "travel"):
                summary[k+"_paired"] = differences(v[use], history[use], CANDIDATE)
        out[label] = summary
    corrections = np.array([np.asarray(r["correction"]).any(-1).sum() for r in rows])
    return dict(stats=out, monitor=monitoring(rows, history),
                altered=int((corrections > 0).sum()), trims=int(corrections.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    args = parser.parse_args()
    panels = {}
    for stage in ("pilot", "test"):
        raw = (args.directory/(stage+".json.gz")).read_bytes()
        source = json.loads(gzip.decompress(raw))
        assert source["roles"][CANDIDATE] == "full"
        if stage == "test":
            assert source["previous"] == panels["pilot"]["digest"]
        d = summarize(source["rows"])
        panels[stage] = dict(roles=source["roles"], digest=sha256(raw).hexdigest(), **d)
        print(stage, *source["roles"])
        for k in ("early", "full"):
            print(k, np.round(d["stats"]["all"][k], 3))
        for k in ("speed", "travel", "jerk"):
            print(k, np.round(d["stats"]["all"]["measured"][k], 3))
        print("monitor", d["monitor"]["full"]["actual"])
    with (args.directory/"summary.json").open("x") as f:
        json.dump(panels, f, allow_nan=False, default=lambda x: x.tolist(), separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
