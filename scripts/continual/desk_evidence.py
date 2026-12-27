"""CL1803. Offline test of an optical fallback on the slots Desk 65 lost.

Only the missing-mark audit and challenge roster come from public observations.
The renders and all their grades are conditional simulation diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from math import dist
from pathlib import Path
import subprocess

from . import camera_reuse, side_mix, side_response

ROOT = Path("artifacts/cl1803_desk_evidence")
FILM = ROOT / "measurements.json.gz"
REPORT = ROOT / "results.json"
LOCK = "a61d8bfb3f691fe12cdea69c37ff164e48c7279e50246f58188e1e85adc24eae"
SOURCE = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/"
PROFILES = ("exclude", "previous_centers")
MEMORY = ("retrieve", "reset", "recent")
KINDS = ("genuine", "near", "far", "still", "empty")


def hash_bytes(data):
    return sha256(data).hexdigest()


def sources():
    """Read the pinned blobs without checking out the physical branch."""
    inputs, hashes = {}, {}
    for name in ("optical", "readings"):
        obj = SOURCE + name + ".csv"
        data = subprocess.check_output(["git", "show", obj])
        hashes[obj] = hash_bytes(data)
        inputs[name] = list(csv.DictReader(io.StringIO(data.decode())))
    return inputs, hashes


def verify_lock():
    if hash_bytes((ROOT / "PROTOCOL.md").read_bytes()) != LOCK:
        raise ValueError("Unexpected CL1803 protocol")


def check_or_record(file, data, record):
    raw = (json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    compressed = file.suffix == ".gz"
    if record:
        with file.open("xb") as out:
            out.write(gzip.compress(raw, mtime=0) if compressed else raw)
    else:
        saved = file.read_bytes()
        if raw != (gzip.decompress(saved) if compressed else saved):
            raise ValueError(f"Regeneration mismatch on {file}")


def challenged(frame):
    return (0 <= float(frame["read_ms"]) < 150 and bool(frame["ball_radius_ratio"])
            and float(frame["ball_radius_ratio"]) > 1.45)


def blank_gate(history, stamp):
    """Histories in seconds. Distinguish an unknown center from no detection."""
    if len(history) < 2:
        return "insufficient"
    (a, u), (b, v) = history[-2:]
    if not (.012 <= b-a <= .085 and 0 < stamp-b <= .115):
        return "spacing"
    if u is None or v is None:
        return "unknown"
    return "forecast" if side_mix.predict(history, stamp, 1.) is not None else "no_descent"


def public_marks(frames):
    """Read-time opportunity audit. No interpolation and no use of phase as input."""
    early, tests, blanks = [], [], []
    history = []
    for row in frames:
        stamp, now = float(row["frame_ms"]), float(row["read_ms"])
        age = round(now-stamp, 6)
        if 0 <= now < 150:
            early.append(bool(row["ball_radius_ratio"]))
        info = dict(stamp_ms=stamp, read_ms=now, age_ms=age, eligible=now > 0 and age >= 9.)
        if row["ball_radius_ratio"]:
            if challenged(row):
                tests.append(dict(**info, ratio=float(row["ball_radius_ratio"]),
                                  point=bool(int(row["point"])), retained=bool(int(row["retained"]))))
            center = None
            if row["gap_r"] and row["dx_r"]:
                center = [float(row["dx_r"]), -float(row["gap_r"])]
            history.append((stamp/1000, center))
        elif now >= 0:
            blanks.append(dict(**info, gate=blank_gate(history, stamp/1000)))
    return dict(early=len(early), missing=early.count(False), challenges=tests, blanks=blanks)


def audit(optical):
    panel = {str(i): public_marks([r for r in optical if int(r["id"]) == i]) for i in range(51, 59)}
    tests = [x for group in panel.values() for x in group["challenges"]]
    blanks = [x for group in panel.values() for x in group["blanks"]]
    if (sum(g["early"] for g in panel.values()), sum(g["missing"] for g in panel.values()),
            len(tests), sum(bool(g["challenges"]) for g in panel.values())) != (39, 0, 12, 7):
        raise ValueError("Recorded size-veto counts disagree with CL1708")
    return dict(groups=panel, early=39, absent_early=0, large=len(tests),
                eligible=sum(r["eligible"] for r in tests), blanks=len(blanks),
                eligible_blanks=sum(r["eligible"] for r in blanks),
                gates={k: sum(r["eligible"] and r["gate"] == k for r in blanks)
                       for k in ("insufficient", "spacing", "unknown", "forecast", "no_descent")})


def grade(view, truth, history, role):
    """Read a frozen five-curve context with earlier observations only."""
    context = view["prior"]
    radius = context["key"][-1]
    pool = history[-4:] if role == "recent" else history
    selector = "carry" if role == "recent" else role
    answers = {k: camera_reuse.measure(dict(context, marks=view["marks"][k]), pool, selector)
               for k in KINDS}
    measured = answers["genuine"]
    index = side_response.POWERS.tolist().index(measured["power"])
    mark = view["marks"]["genuine"][index]
    forecast = view["forecast"]
    if forecast is None:
        status = "no_forecast"
    elif mark is None:
        status = "no_candidate"
    elif measured["area"] is None:
        status = "no_area"
    elif measured["center"] is None:
        status = "size_mismatch"
    elif dist(measured["center"], truth) <= .5*radius:
        status = "correct"
    else:
        status = "wrong"
    raw = view["raw"]
    error = None if forecast is None else dist(forecast, truth)/radius
    return dict(status=status, forecast_error=error,
                raw_correct=bool(raw and dist(raw[:2], truth) <= .5*radius),
                area_count=measured["n"], local=measured["local"], curve=measured["power"],
                false=[k for k in KINDS[1:] if answers[k]["center"] is not None])


def summarize(rows):
    good = [r for r in rows if r["status"] == "correct"]
    ids = sorted({r["id"] for r in rows})
    return dict(n=len(rows), correct=len(good), wrong=sum(r["status"] == "wrong" for r in rows),
                incomplete={k: sum(r["status"] == k for r in rows)
                            for k in ("no_forecast", "no_candidate", "no_area", "size_mismatch")},
                complete=[i for i in ids if all(r["status"] == "correct" for r in rows if r["id"] == i)],
                impostors=sum(len(r["false"]) for r in rows),
                kinds={k: sum(k in r["false"] for r in rows) for k in KINDS[1:]},
                raw_correct=sum(r["raw_correct"] for r in rows),
                borrowed=sum(not r["local"] for r in good),
                within_radius=sum(r["forecast_error"] is not None and r["forecast_error"] <= 1.
                                  for r in rows))


def contrast(rows, reference):
    gain, loss, new = [], [], []
    for x, y in zip(rows, reference, strict=True):
        slot = [x["id"], x["stamp_ms"]]
        if slot != [y["id"], y["stamp_ms"]]:
            raise ValueError("Unpaired comparison")
        if (x["status"] == "correct") != (y["status"] == "correct"):
            (gain if x["status"] == "correct" else loss).append(slot)
        for kind in sorted(set(x["false"])-set(y["false"])):
            new.append([*slot, kind])
        if x["status"] == "wrong" and y["status"] != "wrong":
            new.append([*slot, "wrong"])
    return dict(gains=gain, displaced=loss, new_errors=new)


def score_stream(stream, public, profile, role):
    history, rows = [], []
    if [d["id"] for d in stream] != list(range(51, 59)):
        raise ValueError("Broken chronology")
    for d in stream:
        labels = public["groups"][str(d["id"])]["challenges"]
        for x, test in zip(d["trials"], labels, strict=True):
            if x["stamp_ms"] != test["stamp_ms"]:
                raise ValueError("Challenge timing mismatch")
            result = grade(x[profile], x["truth"], history, role)
            rows.append(dict(id=d["id"], stamp_ms=x["stamp_ms"], eligible=test["eligible"], **result))
        history.append(d["post"][profile])
    all_slots = summarize(rows)
    paired = summarize([r for r in rows if r["id"] in (51, 52)])
    return dict(rows=rows, all=all_slots, paired=paired,
                first=summarize([r for r in rows if r["id"] == 51]),
                later=summarize([r for r in rows if r["id"] >= 55]),
                eligible=summarize([r for r in rows if r["eligible"]]),
                passed=(all_slots["correct"] >= 8 and paired["correct"] == 4
                        and not all_slots["wrong"] and not all_slots["impostors"]))


def score_view(stream, public):
    data = {p: {k: score_stream(stream, public, p, k) for k in MEMORY} for p in PROFILES}
    for p in PROFILES:
        a = data[p]["retrieve"]
        a["versus"] = {k: contrast(a["rows"], data[p][k]["rows"]) for k in MEMORY[1:]}
    a = data["exclude"]["retrieve"]
    better = all(len(v["gains"]) > len(v["displaced"]) and not v["new_errors"]
                 for v in a["versus"].values())
    return dict(profiles=data, better_than_both=better, passed=a["passed"],
                keep_centers=contrast(data["previous_centers"]["retrieve"]["rows"], a["rows"]))


def evaluate(film, public):
    if set(film['streams']) != {'fast', 'moved'} or any(
            set(m) != set(camera_reuse.scene.SCENES) for m in film['streams'].values()):
        raise ValueError('Incomplete mount or camera reconstruction')
    views = {mount: {name: score_view(stream, public) for name, stream in records.items()}
             for mount, records in film["streams"].items()}
    return dict(public=public, views=views, film_sha256=hash_bytes(FILM.read_bytes()),
                passed=all(x["passed"] for m in views.values() for x in m.values()),
                appearance_credit=all(sum(x["better_than_both"] for x in m.values()) >= 2
                                      for m in views.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    verify_lock()
    data, sources_sha = sources()
    film = json.loads(gzip.decompress(FILM.read_bytes()))
    if film["sources"] != sources_sha or any(hash_bytes(Path(p).read_bytes()) != h
                                            for p, h in film["pins"].items()):
        raise ValueError("Acquisition input mismatch")
    report = evaluate(film, audit(data["optical"]))
    check_or_record(REPORT, report, args.record)
    for mount, views in report["views"].items():
        for name, data in views.items():
            print(mount, name, data["profiles"]["exclude"]["retrieve"]["all"])


if __name__ == "__main__":
    main()
