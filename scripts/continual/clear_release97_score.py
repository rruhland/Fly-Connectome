"""Replay the event receipts and the physical response separately. No device access."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import json
from statistics import median
from time import process_time

import numpy as np

from .clear_release97_panel import ROOT, ROLES, base, sim, physics, experiment, clock

C = physics.rig.c
LIFT = physics.rig.play.lift


def validate(params, row, role, model, before, *, freeze=False):
    """Replay the exact actuator receipts and scores, including active clock failures."""
    pulse, departure, _ = ROLES[role]
    record = row["record"]
    assert record is not None
    assert json.loads(json.dumps(asdict(before))) == row["before"]
    exchanges = record["exchanges"]
    read = next(i for i, e in enumerate(exchanges) if e["sampled"] >= pulse)
    assert row["received_read"] == read
    replay = experiment.review(record, model, before, departure, read)
    sim.verify(replay)
    after = before if freeze or role == "frozen" else replay.memory
    assert json.loads(json.dumps(asdict(after))) == row["after"]
    assert replay.reasons == row["reasons"]
    world = physics.Field(params)
    terminal = record["terminal_feedback"]
    for e in exchanges+([terminal] if terminal else []):
        q, _ = world.read(max(0., e["sampled"]))
        expected = (params[:5]+np.r_[0., np.rint(q), 0.]*sim.TICK).tolist()
        assert expected == e["q"][:5]
        if e.get("wrote") or e.get("retained"):
            assert e["sampled"] >= pulse
            world.receive(e["ack"], clock.base.counts(e["issued"][:5], record["home"])[1:4])
    grade = sim.grade(world, record, row["until"])
    assert all(v == row[k] for k, v in grade.items())
    # Contact 1 is NOT included by CL2092's 'power'. Resolve this and
    # the physical second contact separately even if activity ended.
    full = world.samples[1:world.count+1]
    hits = C.contacts(full)
    assert len(hits) > 0
    first = float(hits[0, 3])
    change = next((e["ack"] for e in exchanges if e["issued"] != e["ref"]), None)
    q_time = next((e["sampled"] for e in exchanges+([terminal] if terminal else [])
                   if e["q"][:5] != record["home"]), None)
    motion = next((float(t) for t, y in zip(full[:, 0], full[:, C.Q]) if np.max(abs(y)) >= .5), None)
    window = full[:grade["markers"]]
    contact = C.contacts(window)
    heights = LIFT.common_heights(window, C)
    initial = bool(len(contact) and contact[0, 0] > .05 and heights[0][1] >= .045)
    def ms(t):
        return round(t*1000., 6) if t is not None else None
    return after, dict(active=grade["active"], end=row["end"], power=grade["power"],
        steps=len(exchanges), updated=after.count-before.count, first_power=initial,
        both=initial and grade["power"] > 0, motion=grade["motion"], held=grade["held"],
        start=ms(row["start"]), pulse_read=ms(exchanges[read]["sampled"]), ack=ms(change),
        physical_motion=ms(motion), encoder=ms(q_time), impact=ms(first),
        first_speed_mm_s=ms(float(hits[0, 0])), second=ms(float(hits[1, 3])) if len(hits) > 1 else None,
        second_speed_mm_s=ms(float(hits[1, 0])) if len(hits) > 1 else None)


def power(rows):
    return dict(n=len(rows), on=sum(r["active"] for r in rows), updates=sum(r["updated"] for r in rows),
                total=sum(r["power"] for r in rows),
                reaches=[sum(r["power"] >= n for r in rows) for n in (1, 2, 3, 4, 8)],
                first_power=sum(r["first_power"] for r in rows), both=sum(r["both"] for r in rows))


def summary(rows):
    speeds = {k: median(r[k] for r in rows if r[k] is not None) for k in (
        "first_speed_mm_s", "second_speed_mm_s", "impact", "second", "pulse_read", "start")}
    timing = {}
    for key in ("start", "ack", "physical_motion", "encoder"):
        for hit in ("impact", "second"):
            margins = [r[hit]-r[key] for r in rows if r[key] is not None and r[hit] is not None]
            timing[key+"_"+hit] = dict(n=len(margins), before=sum(m>0 for m in margins),
                                       median_lead_ms=round(median(margins), 5))
    return dict(all=power(rows), first=power([r for r in rows if not r["offer"]]),
                later=power([r for r in rows if r["offer"]]), medians=speeds, lead=timing,
                end=Counter(r["end"] for r in rows), steps=sum(r["steps"] for r in rows),
                motion=np.mean([r["motion"] for r in rows], axis=0).tolist(),
                mean_held=np.mean([r["held"] for r in rows]).item(), max_held=max(r["held"] for r in rows))


def contrast(rows, ref):
    result = {}
    for threshold in (1, 2, 3):
        net = Counter()
        gained = []
        lost = []
        for a, b in zip(rows, ref, strict=True):
            assert (i := a["room"]) == b["room"] and (j := a["offer"]) == b["offer"]
            d = int(a["power"] >= threshold)-int(b["power"] >= threshold)
            net[i] += d
            if d:
                (gained if d > 0 else lost).append([i, j])
        result[str(threshold)] = dict(gained=gained, lost=lost, by_room=net,
                                      omit_best=sum(net.values())-max(net.values()))
    return result


def study(mode):
    groups = defaultdict(list)
    scenes = {}
    model = base.settings()
    for i in range(base.ROOMS[mode]):
        params, _, _ = base.source.play.practice.prepare(mode+"-same", i)
        data = json.load(gzip.open(ROOT/f"{mode}-{i}.json.gz"))
        assert data["mode"] == mode and data["room"] == i
        for role, rows in data["groups"].items():
            before = clock.Curve()
            for j, (p, row) in enumerate(zip(params, rows, strict=True)):
                before, score = validate(p, row, role, model, before)
                groups[role].append(dict(score, room=i, offer=j))
        for scene, trials in data["scenes"].items():
            assert all(t["registered"] for t in trials)
            scenes[scene] = dict(n=len(trials),
                triggers={k: sum(t["triggered"][k] is not None for t in trials)
                          for k in trials[0]["triggered"]})
    comparisons = {}
    for a, b in (("late","ordinary"), ("remote","ordinary"), ("departure","remote"), ("departure","frozen")):
        comparisons[a+"-"+b] = contrast(groups[a], groups[b])
    before = {str(t): sum(r["active"] and r["start"] >= t for r in groups["ordinary"])
              for t in (100, 150, 200, 250)}
    return dict(arms={k: summary(v) for k, v in groups.items()}, contrasts=comparisons,
                unchanged_start=before, faults=scenes), groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Require assertions")
    start = process_time()
    report, offers = {}, {}
    for mode in base.ROOMS:
        report[mode], offers[mode] = study(mode)
    for key, obj in (("summary", report), ("offers", offers)):
        path = ROOT/(key+".json")
        encoded = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(encoded)
        assert path.read_bytes() == encoded
    print("CPU", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
