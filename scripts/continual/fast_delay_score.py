"""CL1878. Independent checks and fixed-optics, moving-arm contact comparisons."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import fast_delay_fit as train, motion_alternative as physical
from .fast_delay_fit import ROOT, motor, fit, pair, prize
from .fast_delay import ROLES, STEP

RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
PANELS = ("ordinary", "delay", "signed", "blank")
quality = fit.replay.verifier


def audit(e, u, log, mode):
    """Independently derive the measured path, forecasts and estimates at each issue."""
    start, stop = e["r"]["start"], e["stop"]
    y = physical.measured(e["p"][0], u)[:-1, 1:4]
    np.testing.assert_allclose(y, log[:, :3], atol=1.e-8, rtol=0.)
    if start is None:
        return None
    last = min(len(log)-1, stop)
    issued = np.diff(u[start-1:last, 1:4], axis=0)
    enc = np.floor(y[start:last+1]/STEP+.5)
    slow, fast, states = motor.replay(e["state"], issued, enc)
    # A final write may have no receipt, and a final receipt may lack another write.
    estimate = np.vstack([np.zeros(6), states])[:stop-start]
    if mode == "lock" and e["j"] is not None:
        estimate[e["j"]+1:] = estimate[e["j"]]
    np.testing.assert_allclose(estimate, log[start:stop, 3:], atol=1.e-8, rtol=0.)
    return dict(change=np.diff(enc, axis=0), slow=slow, fast=fast, state=estimate,
                speed=np.diff(y[start:last+1], axis=0)/STEP)


def errors(lesson):
    a = lesson
    targets = dict(encoder=a["change"], physical=a["speed"])
    pred = dict(slow=a["slow"], fast=a["fast"], reverse=2*a["slow"]-a["fast"],
                recent=np.vstack([np.zeros(3), a["change"][:-1]]))
    out = {}
    for kind, y in targets.items():
        out[kind] = {}
        for role, p in pred.items():
            err = abs(y-p)
            out[kind][role] = dict(early=err[:5].mean(), whole=err.mean(),
                                   axis=err[:5].mean(0), first=err[0].mean())
    return out


def first_change(delta, clock):
    ids = np.flatnonzero(delta)
    return clock[ids[0]] if len(ids) else None


def evaluate(e, r, mode, models, play, sim):
    e = train.prepare(e, mode)
    p, = e["p"]
    start, stop, j = e["r"]["start"], e["stop"], e["j"]
    weights = np.stack([models["fixed" if k == "fixed" else "fast"]["w"] for k in ROLES])
    x = motor.policy(e["x"], e["basis"], weights, ROLES, j)
    memory = np.repeat(e["state"][None], len(ROLES), axis=0)
    u, log = play(p, e, x, memory, detail=True)
    pair.common.validate(e, u)
    q = log[:, :, :3]
    # Reconstruct observations from nominal unrounded motion at every role.
    lessons = [audit(e, cmd, detail, role)
               for cmd, detail, role in zip(u, log, ROLES, strict=True)]
    if start is not None:
        assert (u[:, :start+1] == u[0, :start+1]).all()
        cut = len(u[0]) if j is None else start+j+1
        lock, fast = ROLES.index("lock"), ROLES.index("fast")
        np.testing.assert_array_equal(u[lock, :cut], u[fast, :cut])
        np.testing.assert_array_equal(log[lock, :cut], log[fast, :cut])
    else:
        assert (u == u[0]).all()
    n, high = pair.common.grade(sim, e, u)
    hits = sim(p, u, e["setup"])
    np.testing.assert_array_equal(pair.run.fit.prev.count(hits, e["deadline"], 45), n[6])
    if mode == "ordinary":
        np.testing.assert_array_equal(u[0], e["tape"])
        np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in r["trace"][16:]],
                                   atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(hits[0, hits[0, :, 3] > 0, :5],
                                   np.array(e["r"]["expected"]).reshape(-1, 5), atol=1.e-7, rtol=0.)
        for a, key in ((n, "phases"), (high, "high")):
            np.testing.assert_array_equal(a[:, 0], e["rules"][key])
    clock = np.array([t["obs"]["now"] for t in r["trace"][16:]])
    np.testing.assert_allclose(clock, (np.arange(len(clock))+p[107])/30., atol=1.e-8, rtol=0.)
    lifts = prize.data.motor.heights(hits, e["deadline"])
    info = e["rules"]
    row = dict(seed=r["seed"], panel=info["name"], i=info["i"], start=start, stop=stop,
               expiry=e["deadline"], revision=j, state=e["state"], forecast=lessons[0],
               errors=errors(lessons[0]) if lessons[0] else None)
    for idx, key in enumerate(ROLES):
        cmd = first_change((u[idx] != u[0]).any(1), clock)
        physical_time = first_change(abs(q[idx]-q[0]).sum(-1) > 1.e-8, clock)
        contacts = hits[idx, :, :5]
        row[key] = dict(n=n[6, idx], high=high[6, idx], floor=n[:, idx].min(),
                        strong=high[:, idx].min(), rises=lifts[idx], first=cmd, motion=physical_time,
                        phases=n[:, idx], high_phases=high[:, idx], pitch=u[idx, :, 1:4].astype(int),
                        measured=q[idx], contacts=contacts[contacts[:, 3] > 0],
                        matched=quality.quality.movement(u[idx], q[idx], start, stop, r))
    return row


def paired_contact(rows, role, index):
    """Keep absence explicit. Deadline for a difference is the earlier of two contacts."""
    baseline, candidate, commands, motion = [], [], 0, 0
    for row in rows:
        a, b = row["landing"], row[role]
        if min(len(a["contacts"]), len(b["contacts"])) <= index:
            continue
        x, y = a["contacts"][index], b["contacts"][index]
        if max(x[3], y[3]) >= row["expiry"]:
            continue
        baseline.append(x[:3])
        candidate.append(y[:3])
        limit = min(x[3], y[3])-1.e-10
        commands += int(b["first"] is not None and b["first"] < limit)
        motion += int(b["motion"] is not None and b["motion"] < limit)
    x, y = np.asarray(baseline), np.asarray(candidate)
    return dict(matched=len(x), command_before=commands, movement_before=motion,
                landing=1000*x.mean(0) if len(x) else None,
                candidate=1000*y.mean(0) if len(x) else None)


def summarize(rows):
    ordered = sorted(rows, key=lambda r: (r["panel"], r["i"]))
    scores = {k: np.array([r[k]["n"] for r in ordered]) for k in ROLES}
    out = {}
    for role, n in scores.items():
        selected = [r[role] for r in ordered]
        d = n-scores["landing"]
        tails = [x["matched"]["tail"] for x in selected
                 if x["matched"] and x["matched"]["tail_frames"] == 15]
        groups = d.reshape(-1, 4).sum(1)
        out[role] = dict(**{k: sum(x[k] for x in selected) for k in ("n","high","floor","strong","rises")},
                         reach=(n[:, None] >= np.arange(1, 9)).sum(0), median=np.median(n),
                         earned=d.clip(min=0).sum(), lost=-d.clip(max=0).sum(),
                         displaced=((d < 0) & (n == 0)).sum(), groups=groups, omit=d.sum()-groups.max(),
                         changed=sum(x["first"] is not None for x in selected),
                         motion=quality.continuity(selected, "matched"),
                         tails=len(tails), tail=np.mean(tails) if tails else None,
                         matched=[paired_contact(ordered, role, i) for i in range(3)])
    forecasts = [r["errors"] for r in ordered if r["errors"]]
    for kind, roles in forecasts[0].items():
        out[kind] = {role: {k: np.mean([a[kind][role][k] for a in forecasts], axis=0)
                            for k in fields} for role, fields in roles.items()}
    out["active"] = len(forecasts)
    return out


def screen(report):
    main = report["delay"]["both"]
    f, b = main["fast"], main["landing"]
    def early(key, factor):
        x = report[key]["both"]["encoder"]
        return x["fast"]["early"] <= factor*x["slow"]["early"]
    flags = dict(delay_forecast=early("delay", .90), ordinary_forecast=early("ordinary", 1.),
                 primary=f["n"] > b["n"], fixed=f["n"] > main["fixed"]["n"],
                 negative=f["n"] > max(main["reverse"]["n"], main["rotate"]["n"]),
                 opens=not f["displaced"], omission=f["omit"] > 0,
                 floors=f["floor"] >= b["floor"] and f["strong"] >= b["strong"],
                 tail=f["tail"] <= b["tail"])
    for k in ("ordinary", "signed", "blank"):
        p = report[k]["both"]
        flags[k] = p["fast"]["n"] >= p["landing"]["n"]
    for signal in ("issued", "measured"):
        a, c = f["motion"][signal], b["motion"][signal]
        flags[signal] = (abs(a["speed"]/c["speed"]-1.) <= .05 and a["rapid"] <= c["rapid"]
                         and a["jerk_per_speed"] <= c["jerk_per_speed"])
    return flags


def run(record):
    saved = json.loads(train.FIT.read_bytes())
    if saved["pins"] != train.pins():
        raise ValueError("Training dependencies changed")
    pins = train.pins(Path(__file__), train.FIT, Path(physical.__file__))
    batch = list(fit.batch(test=True))
    assert len(batch) == 48 and not set(saved["seeds"]) & {r["seed"] for e, r in batch}
    panels, report = {}, {}
    with train.runtime() as (play, sim):
        for k in PANELS:
            rows = [evaluate(e, r, k, saved["models"], play, sim) for e, r in batch]
            panels[k] = rows
            report[k] = {name: summarize([r for r in rows if name in (r["panel"], "both")])
                         for name in ("varied", "change", "both")}
            print(k, {role: report[k]["both"][role]["n"] for role in ROLES},
                  "CPU", round(process_time(), 2), flush=True)
    flags = screen(report)
    print(flags, flush=True)
    train.check(RESULT, dict(pins=pins, panels=panels), record)
    train.check(SUMMARY, dict(stats=report, decision=flags), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    run(parser.parse_args().record)
