"""CL1801. Constant or filtered period and arrival corrections under the same readout."""
import gzip
import json
import math
from pathlib import Path

import numpy as np

from . import cycle_feedback_period as screen
from .cycle_feedback_period import ROOT, motor

PERIOD = ROOT/"period.json.gz"
ROLES = ("ordinary", "phase", "free", "reset", "filter", "filter_constant")


def alternative(frames, phase, mode):
    """Correct the phase only on information available at this write."""
    if mode not in ROLES[2:]:
        raise ValueError(mode)
    start = last = request = None
    result = np.zeros_like(phase)
    for j, (t, x) in enumerate(zip(frames, phase, strict=True)):
        e = t["effect"]
        if e["n"] >= 1 and e["request"]:
            request = e["request"]
        if not x[0]:
            continue
        now = t["obs"]["now"]+.5
        if start is None:
            start = request
            interval = min(12., max(6., -60*start["incoming"]/9.81))
            angle = 30*(now-start["time"])/interval
            result[j] = x
        else:
            target = start if mode == "free" else request
            period = min(12., max(6., -60*target["incoming"]/9.81)) if mode == "filter" else interval
            observed = 30*(now-target["time"])/period
            if mode.startswith("filter"):
                angle += 30*(now-last)/interval
                angle += .25*((observed-angle+.5) % 1.-.5)
                interval += .25*(period-interval)
            else:
                angle = observed
            a = 2*math.pi*angle
            y, z = math.cos(a), math.sin(a)
            delta = (interval-9)/3
            result[j] = [1., y, z, y*y-z*z, 2*y*z, delta*y, delta*z]
        last = now
    return result


def evaluate(e, row, before, w, play, sim):
    from . import cycle_feedback_score as score
    from .cycle_feedback_data import common
    assert row["seed"] == before["seed"]
    period = screen.opportunity(e["frames"], e["phase"])
    gated = screen.gate(before, period)
    ref = gated["slots"][0]
    if not gated["enabled"]:
        return [dict(ref, role=role) for role in ROLES]
    p, = e["p"]
    x = [e["x0"]]
    for role in ROLES[1:]:
        b = e["phase"] if role == "phase" else alternative(e["frames"], e["phase"], role)
        x.append(motor.rates(e["x0"], b, w[None])[0])
    u, q = play(p, e, np.stack(x), np.repeat(e["state"][None], len(x), axis=0))
    common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    assert (u[2:, :before["at"]+1] == u[1, :before["at"]+1]).all()
    h = sim(p, u, e["setup"])
    n, high = common.grade(sim, e, u)
    drift = motor.forecast_drift(e, u, q)
    slots = []
    for i, role in enumerate(ROLES):
        if i < 2:
            old = before["slots"][i]
            np.testing.assert_array_equal(u[i, :, 1:4], old["pitch"])
            np.testing.assert_allclose(q[i], old["measured"], atol=1.e-9, rtol=0.)
            np.testing.assert_array_equal(n[:, i], old["phases"])
            np.testing.assert_array_equal(high[:, i], old["high_phases"])
            slots.append(old)
            continue
        changes = np.flatnonzero((u[i] != u[0]).any(axis=1))
        slots.append(dict(role=role, first=int(changes[0]) if len(changes) else None,
                          pitch=u[i, :, 1:4].astype(int), phases=n[:, i], high_phases=high[:, i],
                          hits=n[6, i], high=high[6, i], floor=n[:, i].min(), strong=high[:, i].min(),
                          heights=motor.heights(h[i], e["deadline"]), drift=drift[i],
                          motion=score.movement(u[i], q[i], e["r"]["start"], e["stop"], row)))
    return slots


def paired_drift(rows):
    """Absolute change, per pitch axis, over the same ordinal transitions for both players."""
    previous = [[], []]
    totals = [0, 0]
    for r in rows:
        a, b = (s["complete"] for s in r["slots"][:2])
        pairs = max(0, min(len(a), len(b))-1)
        for i, states in enumerate((a, b)):
            totals[i] += max(0, len(states)-1)
            for j in range(pairs):
                previous[i].append([np.mean(abs(np.subtract(states[j+1][k], states[j][k])))
                                    for k in ("command", "measured")])
    return dict(available=totals, paired=len(previous[0]),
                drift=np.mean(previous, axis=1) if previous[0] else None)


def fourths(row, e):
    old, new = row["slots"][:2]
    if new["hits"] < 4:
        return None
    end = row["deadline"]
    lo = np.maximum(-34, np.asarray(e["origin"])-34)
    following = new["contacts"][5]
    return dict(seed=row["seed"], level=row["level"], ordinary=old["hits"], hits=new["hits"],
                low=new["floor"], previous_room=[s["command"]-lo for s in old["complete"]],
                room=[s["command"]-lo for s in new["complete"]], fourth=new["contacts"][4],
                following=following, before_expiry=0 < following[3] < end, deadline=end)


def sources(files, key):
    from . import cycle_feedback_score as score
    if key == "1755":
        for _, row, e, _ in screen.archives(files):
            yield e, row
    else:
        for f, row, _ in score.examples(int(key), files):
            if f is not None:
                yield score.prepare(int(key), f, row), row


def compare(key, original, files, w, play, sim):
    from . import cycle_feedback_score as score
    rows, fourth, saved = [], [], []
    for (e, trace), r in zip(sources(files, key), original, strict=True):
        slots = evaluate(e, trace, r, w, play, sim)
        period = screen.opportunity(e["frames"], e["phase"])
        gated = screen.gate(r, period)
        rows.append(dict(gated, slots=slots))
        if event := fourths(r, e):
            fourth.append(dict(event, passed=gated["enabled"]))
        if gated["enabled"]:
            saved.append(dict(seed=r["seed"], period=period, trials=slots[2:]))
    groups = {"all": rows, "weak": [r for r in rows if r["level"] < .7]}
    stats = {name: dict(zip(ROLES, score.summarize(part).values(), strict=True))
             for name, part in groups.items()}
    for name, v in stats["all"].items():
        print(key, name, v["hits"], v["heights"], v["high"], v["floor"],
              v["depth"], v["measured"]["pitch"], v["issued"]["pitch"], v["vs_original"]["omit"])
    return dict(stats=stats, rows=saved, fourth=fourth,
                primary_drift=paired_drift(original), gated_drift=paired_drift(rows))


def main():
    from . import cycle_feedback_score as score
    from .cycle_feedback_data import common, engine, inputs, pins, write
    files = inputs() | set(common.inputs()) | {PERIOD, screen.SOURCE, score.FIT, ROOT/"CLOCK.md",
                       Path(__file__), Path(screen.__file__), Path(score.__file__), Path(score.motion_quality.__file__)}
    prior, extra = [json.loads(gzip.decompress(p.read_bytes())) for p in (screen.SOURCE, PERIOD)]
    for d in (prior, extra):
        assert pins(map(Path, d["pins"])) == d["pins"]
    w = np.array(json.loads(score.FIT.read_bytes())["fits"]["recovery"]["weights"])
    histories = {k: v["rows"] for k, v in prior["panels"].items()}
    histories["1755"] = extra["rows"]
    with engine.runtime() as (play, sim):
        panels = {k: compare(k, rows, files, w, play, sim) for k, rows in histories.items()}
    write("clock.json.gz", dict(panels=panels, roles=ROLES), files)


if __name__ == "__main__":
    main()
