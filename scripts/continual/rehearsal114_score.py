"""Chronological replay of all CL2111 decisions and independent earlier Ready schedules."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time

from . import rehearsal114_build as build
from .rehearsal114_build import ROOT, SOURCE, CLOCK, APP, load, convert, encode

PROGRAM = ROOT/APP
PANELS = ("height-0", "height-160", "mjpg-0", "mjpg-2", "mjpg-4", "mjpg-6")


def state(memory, curve, face):
    x = memory.curve
    a, b, c = x.matrix
    assert [[a, b], [b, c]] == curve["information"]
    assert list(x.rhs) == curve["rhs"] and list(x.body) == curve["body"] and x.count == curve["count"]
    assert list(memory.face) == face


def witness(cli, model, rows, role):
    """The archived labels below never enter the actor. Confirm even the expired reads."""
    result = Counter()
    policy = cli.policy
    for i, r in enumerate(rows):
        assert r["j"] == i % 8
        if r["j"] == 0:
            memory = policy.Memory()
        state(memory, r["before"], r["trace"])
        trial = policy.replay(convert(r, complete=True), model, memory, role)
        assert trial.actor.trigger == r["turn"] and trial.actor.drive.errors == r["error"]
        assert ([i for i, p in enumerate(trial.proposals) if p.confirm] == r["confirm"] and
                [i for i, p in enumerate(trial.proposals) if p.rebound] == r["rebounds"])
        last = [0]*5
        for raw, command, step, p in zip(r["log"], r["command"], trial.attempt.steps,
                                         trial.proposals, strict=True):
            assert [p.enabled, p.ended] == raw[5:7]
            delta = [v-u for v, u in zip(command, last, strict=True)]
            assert tuple(v*cli.TICK for v in delta) == p.change
            assert tuple(delta) == cli.counts(step.receipt.issued, step.observation.ref)
            last = command
            result["reads"] += 1
            result["enabled"] += p.enabled
            result["changed_target"] += any(delta)
        evidence = r["reading"]
        if evidence:
            arcs = [list(x) for x in trial.arcs]
            arcs.extend([[0.]*6]*(3-len(arcs)))
            assert arcs == evidence["arcs"]
            assert (list(trial.lag) if trial.lag else None) == evidence["lag"]
        else:
            assert not trial.arcs
        memory = trial.after
        state(memory, r["after"], r["retained"])
        result["offers"] += 1
        result["cue"] += bool(r["turn"])
        result["face_errors"] += len(r["error"])
        result["face_updates"] += memory.face[-1]-trial.before.face[-1]
        result["curve_updates"] += memory.curve.count-trial.before.curve.count
    return result


def summary(rows):
    def med(key):
        values = [o[key] for o in rows if o[key] is not None]
        return round(median(values), 4) if values else None

    fields = ("reads", "waits", "wait_frames", "wait_empty", "wait_multiple", "logged", "proposed",
              "overlap", "proposed_in_wait", "different_issue", "changes_before_proposal",
              "retained_intervals", "moved_after_retained", "idle_gaps", "outside_recorded_limits")
    out = {k: sum(o[k] for o in rows) for k in fields}
    out.update(offers=len(rows), engaged=sum(bool(o["proposed"]) for o in rows),
               activated=sum(bool(o["logged"]) for o in rows),
               comparable=sum(o["delay_ms"] is not None for o in rows),
               preceding_motion=sum(o["first_ms"] is not None and o["changes_before_proposal"] > 0
                                    for o in rows),
               late_vs_recorded=sum((o["delay_ms"] or 0) > 0 for o in rows),
               median_delay_ms=med("delay_ms"), median_cue_age_ms=med("trigger_age_ms"),
               median_minimum_remaining_ms=med("minimum_remaining_ms"),
               least_remaining_ms=min((o["minimum_remaining_ms"] for o in rows
                                       if o["minimum_remaining_ms"] is not None), default=None),
               face=sum(o["face_reads"]-o["before"]["face"][-1] for o in rows),
               curve=sum(o["curve_reads"]-o["before"]["curve"]["count"] for o in rows),
               rejected=sum(bool(o["rejected"]) for o in rows),
               interruptions=sum("interrupted or unknown ending" in o["rejected"] for o in rows))
    for o in rows:
        if o["rejected"]:
            assert o["before"] == o["after"]
    comparisons = {}
    for name in rows[0]["changed_vs"]:
        n = [o["changed_vs"][name] for o in rows]
        comparisons[name] = dict(reads=sum(n), offers=sum(x > 0 for x in n),
                                 first=sum(x > 0 for x in n[::8]))
    out["different"] = comparisons
    return out


def score(cli, model):
    checks, comparisons = {}, {}
    bursts = {"ordinary": [], "higher": [], "mjpegs": []}
    for name in PANELS:
        groups = load(SOURCE/f"{name}.json.gz")
        arms = {"carry": "carry", "fixed": "fixed"}
        if "frozen" in groups:
            arms["frozen"] = "curve_only"
        checks[name] = {k: witness(cli, model, groups[k], v) for k, v in arms.items()}
        key = {"height-0": "ordinary", "height-160": "higher"}.get(name, "mjpegs")
        for i in range(0, len(groups["carry"]), 8):
            batch = groups["carry"][i:i+8]
            offers = cli.history([convert(r) for r in batch], model)["offers"]
            for o, r in zip(offers, batch, strict=True):
                assert o["logged"] == o["overlap"] == o["proposed"] and o["different_issue"] == 0
                assert o["after"]["face"] == tuple(r["retained"])
                assert o["after"]["curve"]["count"] == r["after"]["count"]
            bursts[key].extend(offers)
        print(name, checks[name]["carry"], flush=True)
    for key, rows in bursts.items():
        comparisons[key] = summary(rows)

    prior = {}
    for mode, n in (("proxy", 8), ("mjpg", 2)):
        for i in range(n):
            groups = load(CLOCK/f"{mode}-{i}.json.gz")
            for k in (("ready", "roll", "skip") if mode == "proxy" else ("ready",)):
                rows = cli.history([x["record"] for x in groups[k]], model)["offers"]
                prior.setdefault(mode+"-"+k, []).extend(rows)
    timing = {k: summary(rows) for k, rows in prior.items()}
    for a, b in zip(prior["proxy-roll"], prior["proxy-skip"], strict=True):
        assert b["idle_gaps"] == 1 and a["after"] == b["after"]
        assert a["proposed"] == b["proposed"] and a["changed_vs"] == b["changed_vs"]
    with gzip.open(SOURCE/"hands.json.gz") as f:
        inputs = json.load(f)
    supported = Counter()
    for r in inputs["rows"]:
        onset = cli.supported(r["log"], model)
        assert bool(onset) == bool(r["trigger"])
        if onset:
            assert onset["elapsed_ms"] == cli.ms(r["trigger"]["time"])
            assert onset["read"] == len(r["log"])
        supported[str(r["height"])+"-"+r["scene"]] += bool(onset)
    assert len(inputs["rows"]) == 80
    return dict(witness=checks, same_observations=comparisons, earlier=timing,
                supported_cues=supported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    start = process_time()
    assert PROGRAM.read_bytes() == build.archive()
    sys.path.insert(0, str(PROGRAM.resolve()))
    try:
        from edge import rehearsal114_cli as cli
        assert str(cli.__file__).startswith(str(PROGRAM.resolve())+"/edge/")
        report = score(cli, cli.contents(PROGRAM)[0])
    finally:
        sys.path.pop(0)
    build.verify_or_record("summary.json", encode(report)+b"\n", args.record)
    print("CPU seconds", process_time()-start)


if __name__ == "__main__":
    main()
