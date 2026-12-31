"""CL1954. Timing sensitivity of public CL1955 cues on fixed recordings."""
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from .field_cameras_score import ROOT, dumps
from .field_receipts import Frame


def observe(observer, times, data, masked):
    result = dict(candidate=None, engage=None, rebound=None)
    count = 0
    for j, (t, batch) in enumerate(zip(times, data["batches"], strict=True)):
        frames = []
        for raw in batch:
            f = Frame(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
            if j:
                count += 1
                if masked and count % 4 == 0:
                    f = replace(f, ball=None)
            frames.append(f)
        value = observer.observe_frames(t, data["blade"], tuple(frames))
        for cue in result:
            if getattr(value, cue) and result[cue] is None:
                result[cue] = j
    return result


def agreement(rows, cue):
    timed = [r for r in rows if r["lane"] != "held"]
    p = [(r["mjpg"][cue], r["proxy"][cue]) for r in timed]
    kept = [(a, b) for a, b in p if a is not None and b is not None]
    missing = sum(a is None and b is None for a, b in p)
    shared = sum(abs(a-b) <= 1 for a, b in kept)
    return dict(n=len(timed), both_missing=missing, within_one=shared,
                agreement=(shared+missing)/len(timed),
                mjpg_only=sum(a is not None and b is None for a, b in p),
                proxy_only=sum(a is None and b is not None for a, b in p),
                displaced=sum(abs(a-b) > 1 for a, b in kept))


def report(rows, mode):
    timed = [r for r in rows if r["lane"] != "held"]
    candidate = [1000*(r["first"]-r["times"][r[mode]["candidate"]]) for r in timed
                 if r[mode]["candidate"] is not None and r["first"] is not None]
    leads = [1000*(r["first"]-r["times"][r[mode]["engage"]]) for r in timed
             if r[mode]["engage"] is not None and r["first"] is not None]
    return dict(n=len(timed), leads_ms=leads, before=sum(v > 0 for v in leads),
                candidate_ms=candidate, candidate_elbow=sum(v >= 67 for v in candidate),
                elbow=sum(v >= 67 for v in leads), median_ms=float(np.median(leads)) if leads else None,
                held=sum(r["lane"] == "held" for r in rows),
                false_held=sum(r[mode]["engage"] is not None for r in rows if r["lane"] == "held"),
                **{k: sum(r[mode][k] is not None for r in timed) for k in ("engage", "candidate", "rebound")})


def evaluate():
    from .field_vision import Observer
    source = ROOT / "pairs.json.gz"
    bank = json.loads(gzip.decompress(source.read_bytes()))
    for p, old in bank["pins"].items():
        if sha256(Path(p).read_bytes()).hexdigest() != old:
            raise ValueError("Camera pair inputs changed")
    paths = [source, Path(__file__).resolve().relative_to(Path.cwd()),
             Path("scripts/continual/field_vision.py"), Path("scripts/continual/field_receipts.py")]
    summary, readings = {}, []
    for label in ("original", "A", "B"):
        for masked in (False, True):
            rows = []
            for item in bank["rows"]:
                if item["phase"] != label:
                    continue
                data = {k: v for k, v in item.items() if k not in ("mjpg", "proxy")}
                for mode in ("mjpg", "proxy"):
                    data[mode] = observe(Observer(), data["times"], item[mode], masked)
                rows.append(dict(data, masked=masked))
            key = label + ("_missing" if masked else "")
            summary[key] = dict(mjpg=report(rows, "mjpg"), proxy=report(rows, "proxy"),
                                agreement={k: agreement(rows, k) for k in ("engage", "candidate", "rebound")})
            readings.extend(rows)
    return dict(scores=summary, records=readings,
                pins={str(p): sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    payload = dumps(evaluate())
    if sys.argv[1:] == ["--json"]:
        sys.stdout.buffer.write(payload)
    elif (ROOT / "cues.json").read_bytes() != payload:
        raise ValueError("Cues differ")
    else:
        print("Verified paired cue timing and visibility")
