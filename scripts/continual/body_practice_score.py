"""Audit CL1854 tracking and settling without loading a simulator."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cl1854_body_practice")
HZ = 30.
SCALE = HZ * 360 / 4096
ACTIVE = 16


def reversals(velocity):
    """Input (movement, read, role, axis). Keep quiet intervals on the clock."""
    clock = np.arange(1, velocity.shape[1]+1)[None, :, None, None]
    previous = np.zeros(velocity.shape, dtype=int)
    moving = abs(velocity) * SCALE > 3.
    previous[:, 1:] = np.maximum.accumulate(clock * moving, axis=1)[:, :-1]
    past = np.take_along_axis(velocity, np.maximum(0, previous-1), axis=1)
    turns = moving & (previous > 0) & (velocity * past < 0.)
    previous[:, 1:] = np.maximum.accumulate(clock * turns, axis=1)[:, :-1]
    rapid = turns & (previous > 0) & (clock - previous <= 3)
    return turns.sum(1), rapid.sum(1)


def signal(position, desired):
    """Position includes start. Hold metrics use the 15 post-request intervals."""
    u = np.diff(position, axis=1)
    turns, rapid = reversals(u)
    speed = np.sqrt((u**2).sum(-1).mean(1))
    jerk = np.sqrt((np.diff(u, n=2, axis=1)**2).sum(-1).mean(1))
    onset = np.any(abs(u[:, :ACTIVE]) * SCALE > 3., axis=-1)
    first = np.where(onset.any(1), 1 + onset.argmax(1), ACTIVE+1)
    hold = position[:, ACTIVE:]
    lo = np.minimum(hold[:, :1], hold[:, -1:])
    hi = np.maximum(hold[:, :1], hold[:, -1:])
    overshoot = np.maximum(hold-hi, lo-hold).max((1, 3))
    unsettled = (abs(hold - hold[:, -1:]) > .5).any(-1)
    settle = (unsettled * np.arange(1, hold.shape[1]+1)[None, :, None]).max(1)
    return dict(speed=speed*SCALE, jerk=jerk*HZ**2 / np.maximum(1.e-10, speed),
                onset=first, silent=~onset.any(1), turns=turns, rapid=rapid,
                velocity_error=abs(u[:, :ACTIVE] - desired[:, :ACTIVE]).mean((1, 3))*SCALE,
                travel=abs(np.diff(hold, axis=1)).sum(1).max(-1),
                overshoot=overshoot, settle=settle*1000./HZ)


def differences(values, groups, full):
    """Minimum advantage after omitting each history. Weight movements equally."""
    delta = values - values[:, full, None]
    ids = np.unique(groups)
    group = np.stack([delta[groups == i].mean(0) for i in ids])
    omitted = np.stack([delta[groups != i].mean(0) for i in ids]) if len(ids)>1 else group
    return dict(omit=omitted.min(0), wins=(delta > 1.e-9).sum(0),
                losses=(delta < -1.e-9).sum(0), history_wins=(group > 1.e-9).sum(0),
                history_losses=(group < -1.e-9).sum(0))


def selections(rows, u, request):
    j = np.array([r["j"] for r in rows])
    switch = np.array([r["schedule"].index("B") for r in rows])
    back = np.array([r["schedule"].index("A", k) for r, k in zip(rows, switch, strict=True)])
    repeat = np.array([k > 0 and r["schedule"][k] == r["schedule"][k-1]
                       for r, k in zip(rows, j, strict=True)])
    weak = np.array([r["peak"] <= 2 for r in rows])
    table = np.array([r["key"] != "other" for r in rows])
    limited = (u[:, :, 0] != request).any(axis=(1, 2))
    return dict(all=j >= 0, first=j == 0, second=j == 1, switch=j == switch, back=j == back,
                repeat=repeat, table=table, generic=~table, weak=weak, strong=~weak,
                limited=limited, feasible=~limited)


def summarize(rows, roles):
    full = roles.index("full")
    u, q, actual, request, target, pred = (
        np.stack([r[k] for r in rows]) for k in ("u", "q", "actual", "request", "target", "predictions"))
    np.testing.assert_array_equal(np.floor(actual + .5), q)
    err = abs(q[:, 1:] - target[:, :, None]).mean(-1)
    residual = abs(pred - (q[:, 2:7] - q[:, :5])).mean(-1)
    fields = dict(full=err.mean(1), early=err[:, :5].mean(1), active=err[:, :ACTIVE].mean(1),
                  hold=err[:, ACTIVE:].mean(1), final=err[:, -1],
                  forecast=residual.mean(1), first_forecast=residual[:, 0])
    desired = np.diff(target, prepend=0., axis=1)[:, :, None]
    issued = np.concatenate([np.zeros_like(u[:, :1]), u.cumsum(1)], axis=1)
    signals = {"issued": signal(issued, desired), "measured": signal(actual, desired)}
    changes = (u != u[:, :, full, None]).any(-1)
    earned = fields["full"] <= 2.
    groups = np.array([r["h"] for r in rows])
    out = {}
    for label, use in selections(rows, u, request).items():
        if not use.any():
            continue
        wins = earned[use]
        stats = dict(n=int(use.sum()), success=wins.sum(0),
                     saved=(wins[:, full, None] & ~wins).sum(0),
                     lost=(~wins[:, full, None] & wins).sum(0),
                     first_change=changes[use, 0].sum(0),
                     early_change=changes[use, :5].any(1).sum(0),
                     active_change=changes[use, :ACTIVE].any(1).sum(0),
                     changed=changes[use].any(1).sum(0),
                     extra=u[use, ACTIVE+1:].any((1, 3)).sum(0))
        stats.update({k: v[use].mean(0) for k, v in fields.items()})
        for k in ("full", "early", "active", "forecast"):
            stats[k+"_paired"] = differences(fields[k][use], groups[use], full)
        for name, values in signals.items():
            stats[name] = {}
            for k, v in values.items():
                reduce = np.sum if k in ("turns", "rapid", "silent") else np.mean
                stats[name][k] = reduce(v[use], axis=0)
            for k in ("travel", "overshoot", "settle"):
                stats[name][k+"_max"] = values[k][use].max(0)
        out[label] = stats
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"results.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT/"summary.json")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    data = json.loads(gzip.decompress(raw))
    roles = data["roles"]
    stats = {k: summarize(v, roles) for k, v in data["panels"].items()}
    for key, panel in stats.items():
        print(key, *roles)
        for name in ("all", "first", "switch", "back", "repeat"):
            print(name, np.round(panel[name]["full"], 3))
    out = dict(roles=roles, stats=stats, source=sha256(raw).hexdigest())
    with args.output.open("x") as f:
        json.dump(out, f, allow_nan=False, default=lambda a: a.tolist(), separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
