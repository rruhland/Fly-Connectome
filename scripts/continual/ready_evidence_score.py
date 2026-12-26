"""CL1484. Offline replay with public camera marks and CL1458 prefix scores."""
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import process_time

from .ready_evidence import LEVELS, cuts, describe, inspect

ROOT = Path("artifacts/cl1484_ready_evidence")
SOURCE = Path("artifacts/cl1442_renew_motion")
HOLDS = Path("artifacts/cl1458_support_hold/results.json")
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/"
LOCK = "901f245de815471385c8fc7a319023a35e3bc26f450ec8663797f41676e96cb1"
HOLD_HASH = "f5315f6f27a849d3d03b3a4bbbd74b7bbbe8678ea7155487ed2fe3b27a0bb7a1"
STRESSES = ("timed", "raw", *LEVELS)


def desk_rows(optical, readings):
    """Respect frame timestamps for changes, read timestamps for availability."""
    batch = {}
    for f in optical:
        now = float(f["read_ms"])
        if now < 0:
            continue
        batch.setdefault(now, []).append(dict(
            stamp=float(f["frame_ms"]), point=f["point"] == "1",
            ball=bool(f["ball_radius_ratio"]), face=f["face"] == "1",
            gap=float(f["gap_r"]) if f["gap_r"] else None,
            wrist=f["wrist"] == "1"))
    reads = [(float(r["read_ms"]), batch.pop(float(r["read_ms"]), [])) for r in readings]
    assert not batch and reads[0][0] == 0
    return reads


def hardware(archive, pins):
    def load(name):
        key = DESK + name + ".csv"
        data = subprocess.check_output(["git", "show", key])
        pins[key] = sha256(data).hexdigest()
        assert pins[key] == archive["pins"][key]
        return list(csv.DictReader(data.decode().splitlines()))

    frames, readings = load("optical"), load("readings")
    windows = {}
    assert set(archive["clocks"]) == {str(i) for i in range(51, 59)}
    for key, clock in archive["clocks"].items():
        reads = desk_rows(*([f for f in data if f["id"] == key] for data in (frames, readings)))
        rows = inspect(reads)
        assert [r["ok"] for r in rows] == [r["ok"] for r in clock]
        info = describe(rows)
        active = [f for _, batch in reads for f in batch]
        rejected = [f for f in active if not f["point"]]
        info.update(frames=len(active), rejected=len(rejected),
                    rejected_pairs=sum(f["gap"] is not None for f in rejected),
                    rejected_below=sum(f["gap"] is not None and f["gap"] < 0 for f in rejected),
                    missing_face=sum(not f["face"] for f in active),
                    missing_ball=sum(not f["ball"] for f in active),
                    stale=sum(r["stale"] for r in rows),
                    joined=sum(len(batch) > 1 for _, batch in reads))
        windows[key] = info
    return windows


def simulated(record):
    """Reconstruct CL1470 scale from paired public marks before activation."""
    frames = iter(record["detections"])
    held = []
    radius = None
    reads = []
    for item in record["trace"]:
        obs = item["obs"]
        now = obs["now"]
        batch = []
        for point, (stamp, face), hand in zip(obs["samples"], obs["frames"], obs["hand"], strict=True):
            f = next(frames)
            ball = f["ball"]
            assert f["gate"]["stamp"] == stamp and f["face"] == face and f["wrist"] == hand
            wrist = bool(hand and hand["ball"])
            if radius is None:
                if ball and face and wrist and now - hand["stamp"] <= .068 and abs(ball[0]-face[0]) < .75*face[2]:
                    held.append(ball[2])
                    if len(held) == 5:
                        radius = median(held)
                else:
                    held.clear()
                assert not point
            gap = (face[1]-ball[1])/radius if ball and face and radius else None
            batch.append(dict(stamp=stamp*1000, point=bool(point), gap=gap, ball=bool(ball),
                              face=bool(face), wrist=wrist))
        if item["started"] and not item["stopped"]:
            assert radius is not None
            reads.append((1000*now, batch))
    assert next(frames, None) is None
    return inspect(reads)


def grade(record, base, desk):
    """All contact information stays in this independent grading adapter."""
    rows = simulated(record)
    native = describe(rows)
    assert record["seed"] == base["seed"] and record["offer"] == base["offer"]
    assert native["n"] == base["active"] == len(base["scores"]) - 1
    assert native["cut"] == base["native"]["cut"]
    assert [i for i, r in enumerate(rows) if not r["ok"]] == base["missing"]
    scores = base["scores"]
    hits = []
    for c in record["contacts"][1:]:
        if c["speed"] <= .05 or c["rise"] < .045:
            break
        hits.append(c)
    assert len(hits) == base["original"] == scores[-1]
    original = scores[native["cut"]]
    direct = {}
    for k in LEVELS:
        alert = native["first"][k]
        at = rows[alert]["now"] if alert < len(rows) else None
        def ahead(contacts):
            return sum(1000*c["time"] > at + 1e-6 for c in contacts) if at is not None else 0
        direct[k] = dict(alert=alert if at is not None else None,
                         ms=at - rows[0]["now"] if at is not None else None,
                         later=ahead(record["contacts"]), powered=ahead(hits),
                         score=scores[min(alert, native["cut"])])
    crossed = {}
    for name, clock in desk.items():
        cut = cuts(native, clock)
        assert cut["timed"] == base["table"][name]["cut"]
        assert min(native["cut"], clock["n"]) == base["coverage"][name]["cut"]
        assert scores[cut["timed"]] == base["table"][name]["score"]
        crossed[name] = dict(cut=cut, scores={k: scores[i] for k, i in cut.items()})
    return dict(seed=base["seed"], room=base["room"], offer=record["offer"], full=len(hits),
                native=original, low=native["low"], direct=direct, crossed=crossed)


def stats(scores, reference):
    delta = [x - y for x, y in zip(scores, reference, strict=True)]
    return dict(hits=sum(scores), runs=[sum(v >= i for v in scores) for i in range(1, 5)],
                gained=sum(max(0, d) for d in delta), displaced=sum(max(0, -d) for d in delta),
                wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta))


def values(rows, key):
    return [w["scores"][key] for r in rows for w in r["crossed"].values()]


def summary(rows):
    out = {}
    for k in LEVELS:
        alerts = [r["direct"][k] for r in rows]
        out[k] = dict(alerts=sum(a["alert"] is not None for a in alerts),
                      later=sum(a["later"] > 0 for a in alerts),
                      future_hits=sum(a["powered"] for a in alerts),
                      **stats([a["score"] for a in alerts], [r["native"] for r in rows]))
    for k in STRESSES:
        scores = values(rows, k)
        out["cross_" + k] = dict(
            **stats(scores, values(rows, "timed")),
            first=sum(values([r for r in rows if r["offer"] == 0], k)),
            rooms=[sum(values([r for r in rows if r["room"] == j], k)) for j in range(4)],
            earlier=sum(w["cut"][k] < w["cut"]["timed"] for r in rows for w in r["crossed"].values()),
            later=sum(w["cut"][k] > w["cut"]["timed"] for r in rows for w in r["crossed"].values()))
    return out


def run():
    pins = {}
    def pin(file, expected=None):
        raw = file.read_bytes()
        pins[str(file)] = sha256(raw).hexdigest()
        if expected:
            assert pins[str(file)] == expected, file
        return raw

    pin(ROOT / "PROTOCOL.md", LOCK)
    for path in ("scripts/continual/ready_evidence.py", "scripts/continual/ready_evidence_score.py",
                 "tests/test_ready_evidence.py"):
        pin(Path(path))
    archive = json.loads(pin(HOLDS, HOLD_HASH))
    desk = hardware(archive, pins)
    runs, online = {}, {}
    for panel in ("cl1420", "cl1434"):
        for mode in ("vision", "frozen"):
            role = panel + "_" + mode
            holds = archive["results"][role]["rows"]
            rows = []
            for room in range(4):
                path = SOURCE / panel / mode / "local" / f"part-{room}.json.gz"
                part = json.loads(gzip.decompress(pin(path, archive["pins"][str(path)])))
                assert [r["offer"] for r in part] == list(range(9))
                assert not any(t["started"] for t in part[-1]["trace"])
                for record in part[:-1]:
                    base = holds[len(rows)]
                    assert base["room"] == room
                    rows.append(grade(record, base, desk))
            assert len(rows) == len(holds) == 32
            runs[role] = dict(rows=rows, summary=summary(rows))
        a, b = (runs[panel + "_" + k]["rows"] for k in ("vision", "frozen"))
        for x, y in zip(a, b, strict=True):
            assert x["seed"] == y["seed"] and x["offer"] == y["offer"]
            if not x["offer"]:
                assert x == y
        online[panel] = {k: stats(values(a, k), values(b, k)) for k in STRESSES}
    return dict(pins=pins, desk=desk, runs=runs, online_vs_frozen=online)


def main():
    if not __debug__:
        raise RuntimeError("Source checks require enabled assertions")
    def cpu():
        times = os.times()
        return process_time() + times.children_user + times.children_system

    start = cpu()
    data = run()
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    path = ROOT / "results.json"
    if sys.argv[1:] == ["--verify"] or path.exists():
        assert path.read_text() == raw
    elif not sys.argv[1:]:
        with path.open("x") as out:
            out.write(raw)
    else:
        raise ValueError("Use --verify or no arguments")
    print("Replay CPU seconds", round(cpu()-start, 3))
    print(json.dumps(data["online_vs_frozen"], indent=2))


if __name__ == "__main__":
    main()
