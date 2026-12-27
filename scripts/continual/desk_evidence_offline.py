"""CL1803. Validate the local numeric report against CL1784 and package it."""
from __future__ import annotations

import argparse
import gzip
from io import BytesIO
import json
from math import dist, isclose
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import desk_evidence as study, desk_evidence_check as check

ROOT = study.ROOT
PLAN = ROOT / "OFFLINE.md"
LOCK = "d0b033d4f209173b7c7c84e722fe8900c44163c939aeacd6874ddd29db5c4435"
BASE = ROOT.parent / "cl1784_travel_play"
PLAY = ROOT.parent / "cl1794_side_play" / "moving"
PACKAGE = ROOT / "side-search.zip"
RESULT = ROOT / "offline.json"


def project(tape):
    """Use the public numeric subset from CL1788's review kit."""
    active = next((t["obs"]["now"] for t in tape["trace"] if t["started"]), None)
    rows = tape["detections"]
    end = next(j for j, d in enumerate(rows) if d["gate"]["stamp"] >= .2)+3
    if len(rows) < end:
        raise ValueError("Expected three diagnostic slots")
    rows = rows[:end]
    faces = [d["face"] for d in rows if d["face"] and d["gate"]["read"] < 0][:5]
    data = dict(version=3, summary=dict(demo=False), active=None if active is None else 100.+active,
                survey=dict(blade=list(map(median, zip(*faces)))), samples=[], marks=[],
                onset=dict(wrist=[]))
    for d in rows:
        gate, w = d["gate"], d["wrist"]
        ball = w and w["ball"]
        data["marks"].append([d["face"] and d["face"][:2], d["ball"], ball])
        data["samples"].append(dict(stamp=100.+gate["stamp"], sampled=100.+gate["read"]))
        data["onset"]["wrist"].append([100.+w["stamp"]]*2 if ball else None)
    return data, rows


def verify(data, rows, masks, first):
    """Call the frozen reference on raw simulated stamps and centers."""
    report = check.review(data)
    start = data["active"]-100.
    previous = [d["ball"][2] for d in rows
                if d["gate"]["read"] < start-1.e-8 and d["ball"]][:5]
    if len(previous) < 5:
        if report["status"] != "no reference" or first:
            raise ValueError("Missing reference on intervention")
        return dict(status=report["status"])
    r = median(previous)
    events = iter(report["events"])
    histories = {"all_marks": [], "exclude_large": []}
    result = []
    found = False
    for d in rows:
        gate, ball = d["gate"], d["ball"]
        t, read = gate["stamp"], gate["read"]
        large = ball is not None and ball[2] >= 1.45*r
        if read >= start-1.e-8 and (ball is None or large):
            event = next(events)
            by_time = read > start+1.e-8 and read-t >= .009
            if (event["kind"] != ("large" if large else "missing")
                    or abs(event["read_ms"]-1000*(read-start)) > 1.e-5
                    or abs(event["age_ms"]-1000*(read-t)) > 1.e-5 or event["timing"] != by_time):
                raise ValueError("Event or timing mismatch")
            for key, history in histories.items():
                f = study.side_mix.predict(history, t, r)
                if (event[key]["gate"] == "descent") != (f is not None):
                    raise ValueError("Forecast mismatch")
                if large and f is not None:
                    if not isclose(dist(f, ball[:2])/r, event[key]["distance_radii"], abs_tol=1.e-8):
                        raise ValueError("Distance mismatch")
            mask = next((x for x in masks if x["stamp"] == t), None)
            cause = ("large" if large else "outside" if mask is None else
                     "absent" if mask["mark"] is None else "omitted" if mask["remove"] else "other")
            if cause == "other":
                raise ValueError("Unexplained missing mark in challenge window")
            match = first is not None and t == first["stamp"]
            if match:
                found = True
                pred = study.side_mix.predict(histories["all_marks"], t, r)
                if (cause != "absent" or not by_time or pred is None
                        or dist(pred, first["data"]["forecast"]) > 1.e-8):
                    raise ValueError("CL1794 opportunity mismatch")
            result.append(dict(**event, cause=cause, intervention=match))
        if ball:
            histories["all_marks"].append((t, ball))
            if not large:
                histories["exclude_large"].append((t, ball))
    if next(events, None) is not None or found != (first is not None):
        raise ValueError("Unmatched event or intervention")
    return dict(status=report["status"], events=result)


def compute():
    if study.hash_bytes(PLAN.read_bytes()) != LOCK:
        raise ValueError("Unexpected offline validation protocol")
    files = [Path(m.__file__) for m in (check, check.reader, study.side_mix)]
    files.extend((Path(__file__), PLAN))
    panel = []
    for i in range(28):
        role = "prior" if i < 24 else "select"
        p = BASE / f"{role}-{i}.json.gz"
        q = BASE / f"cost-{role}-{i}.json"
        s = PLAY / q.name
        files.extend((p, q, s))
        tape, = json.loads(gzip.decompress(p.read_bytes()))
        if tape["seed"] != 178401+i:
            raise ValueError("CL1784 order changed")
        data, rows = project(tape)
        if i >= 24:
            try:
                check.review(data)
            except ValueError as error:
                if str(error) != "No recorded activation":
                    raise
                panel.append(dict(seed=tape["seed"], status="unlaunched"))
                continue
            raise ValueError("Accepted unlaunched control")
        if i == 4:
            example = data
        masks, = json.loads(q.read_bytes())["log"]
        ledger = json.loads(s.read_bytes())["ledger"]
        first = next((x for x in ledger if x.get("measured")), None)
        panel.append(dict(seed=tape["seed"], **verify(data, rows, masks, first)))
    return dict(pins=study.camera_reuse.scene.pins(files), panel=panel), example


def bundle(items):
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for name, content in items.items():
            archive.writestr(ZipInfo(name, (2026, 12, 27, 0, 0, 0)), content,
                             compress_type=ZIP_DEFLATED)
    return out.getvalue()


def package(example):
    app = bundle({"__main__.py": Path(check.__file__).read_bytes(),
                  "ready_optical_check.py": Path(check.reader.__file__).read_bytes()})
    return bundle({"review.pyz": app, "simulated.json": json.dumps(example, allow_nan=False)+"\n",
                   "START.md": (ROOT / "START.md").read_bytes()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    report, simulated = compute()
    study.check_or_record(RESULT, report, args.record)
    data = package(simulated)
    if args.record:
        with PACKAGE.open("xb") as out:
            out.write(data)
    elif data != PACKAGE.read_bytes():
        raise ValueError("Changed package")
