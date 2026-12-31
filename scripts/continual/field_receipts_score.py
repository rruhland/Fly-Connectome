"""Reproduce CL1952 from public files. No live or simulator modules."""
import argparse
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from zipfile import ZipFile

from . import field_receipts as reader

ROOT = Path("artifacts/cl1952_field_receipts")
PROTOCOL = "f7b8ddfd660347b6eb81e36b09a673a80eaa266330d810e013570d8db4571b8b"
ARCHIVE = Path("artifacts/cl1611_ready_review/ready-review.zip")
EARLIER = Path("artifacts/cl1300_ready_feedback/example")
MOTOR = "artifacts/cl694_encounter_repeat/reset-0.json.gz"
DESK = "artifacts/real_bouncing/desk65/"
PINS = [MOTOR, *(DESK+name+".csv" for name in ("attempts", "optical", "readings")),
        *("scripts/bouncing/"+name+".py" for name in
          ("practice", "ready", "attempt", "desk", "sandbox_stream", "bridge", "waiting")),
        *("scripts/continual/bounce_"+name+".py" for name in ("pipeline", "desk", "measured"))]


def digest(data):
    return sha256(data).hexdigest()


def published():
    """Read immutable blobs as data. Do not import the other branch's code."""
    blobs = {k: subprocess.check_output(["git", "show", f"{reader.PIN}:{k}"]) for k in PINS}
    motor = json.loads(gzip.decompress(blobs[MOTOR]))["record"]["tape"]["motor"]
    assert all(rate / (.8 * 60) == reader.STRIDE for rate in motor["target_rate_limit_rad_s"][:5])
    desk = {}
    for name in ("attempts", "optical", "readings"):
        rows = list(csv.DictReader(blobs[DESK+name+".csv"].decode().splitlines()))
        desk[name] = [r for r in rows if 51 <= int(r["id"]) <= 58]
    activations = {r["id"] for r in desk["attempts"]}
    reads = {(r["id"], r["read_ms"]) for r in desk["readings"]}
    assert len(activations) == 8 and len(reads) == 205
    assert all((r["id"], r["read_ms"]) in reads and float(r["frame_ms"]) <= float(r["read_ms"])
               for r in desk["optical"] if float(r["read_ms"]) >= 0)
    return ({k:digest(v) for k,v in blobs.items()},
            dict(activations=len(activations), active_reads=len(reads),
                 written=sum(int(r["wrote"]) for r in desk["readings"]),
                 optical=len(desk["optical"]),
                 timing_faults=sum(r["end"] == "Timing discontinuity" for r in desk["attempts"]),
                 native_v3=False))


def source():
    with ZipFile(ARCHIVE) as z:
        return [json.loads(z.read(f"ready-review/example/drop-{i}.json")) for i in range(3)]


def native(raw):
    """Construct synthetic receipts. This is format testing, never physical data.

    CL1611's marker tuples and sensor positions are preserved. Supply a vertical
    point in a synthetic local coordinate frame, using only earlier held radii
    and the original point presence flag. The older export gives a repeated
    wrist exposure different processing times. Retain its first availability.
    """
    d = deepcopy(raw)
    d["synthetic"] = True
    d["center"] = [0., 0., .18]
    d["home"] = d["exchanges"][0]["ref"][:5]
    d["summary"].update(role="pan", detected_release=True)
    d["survey"]["profile"] = "desk1"
    d["onset"]["profile"] = "pause2"
    d["wrist_relay"] = dict(profile="react1", holds=[], resumed=[], uses=[])
    by = d["survey"]["blade"][1]
    held, dates = [], {}
    for sample, (_, ball, _), clock in zip(d["samples"], d["marks"], d["onset"]["wrist"], strict=True):
        if clock:
            clock[1] = dates.setdefault(clock[0], clock[1])
        if sample["sampled"] < d["active"] and ball:
            held.append(ball[2])
        if sample["point"] is not None:
            height = (by-ball[1])*.020/median(held[:5])-.026
            sample["point"] = [0., 0., .18+height]
    for row in d["exchanges"]:
        at = row["sampled"]
        diff = [u-r for u,r in zip(row["issued"], row["ref"], strict=True)]
        assert diff[-1] == 0
        row.update(sensed=at+.0002, chosen=at+.0008,
                   request=[v/reader.STRIDE for v in diff[:5]], wrote=at>=d["active"])
        if row["wrote"]:
            row["output_caps_raw"] = [100]*6  # invented fixture metadata
            if not any(diff) and at>d["active"]:
                row.update(wrote=False, retained=True)
    return d


def audit(raw, data):
    record = reader.parse(data)
    assert len(record.steps) == len(raw["exchanges"])+int(bool(raw.get("terminal_feedback")))
    t0 = raw["exchanges"][0]["sampled"]
    seen = 0
    for i, step in enumerate(record.steps):
        obs = step.observation
        terminal = i == len(raw["exchanges"])
        row = raw["terminal_feedback"] if terminal else raw["exchanges"][i]
        assert obs.q == tuple(row["q"][:5]) and obs.ref == tuple(row["ref"][:5])
        assert obs.time == row["sampled"]-t0
        assert obs.active == (row["sampled"] >= raw["active"])
        assert bool(step.receipt) == bool(step.request) == (not terminal)
        if not terminal:
            assert step.receipt.issued == tuple(row["issued"][:5])
            assert step.receipt.ack == row["ack"]-t0
        for frame in obs.frames:
            sample, marks = raw["samples"][seen], raw["marks"][seen]
            assert obs.time == sample["sampled"]-t0 and frame.stamp == sample["stamp"]-t0
            assert frame.stamp <= frame.processed <= obs.time
            assert [list(x) if x else None for x in (frame.face, frame.ball, frame.wrist)] == marks
            assert (sample["point"] is None) == (frame.point is None)
            if frame.wrist:
                assert frame.wrist_stamp <= frame.wrist_processed <= obs.time
            seen += 1
    assert seen == len(raw["samples"])
    return dict(reader.summary(record),
                empty=sum(not s.observation.frames for s in record.steps),
                multiple=sum(len(s.observation.frames)>1 for s in record.steps),
                wrist_reuse=sum(f.wrist_repeated for s in record.steps for f in s.observation.frames))


def encode(data):
    return (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()


def outputs():
    assert digest((ROOT/"PROTOCOL.md").read_bytes()) == PROTOCOL
    pinned, desk = published()
    inputs = dict(pin=reader.PIN, blobs=pinned, local={str(p):digest(p.read_bytes())
                  for p in [ARCHIVE, *sorted(EARLIER.glob("*.json"))]})
    fixtures = source()
    out = {ROOT/"inputs.json":inputs}
    partial, strict = [], []
    for d in [*fixtures, *(reader.load(p) for p in sorted(EARLIER.glob("*.json")))]:
        try:
            reader.parse(d)
        except reader.InvalidRecord:
            pass
        else:
            raise AssertionError("Incomplete record passed strict mode")
        a = reader.parse(d, partial=True)
        assert not a.eligible and not list(a.transitions())
        partial.append(reader.summary(a))
    for i, raw in enumerate(fixtures, 1):
        data = native(raw)
        out[ROOT/f"example/{i:03}.json"] = data
        strict.append(audit(raw, data))
    assert [r["eligible"] for r in strict] == [True, True, False]
    out[ROOT/"scores.json"] = dict(synthetic=strict, partial=partial, public_desk_65=desk)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to verify these fixtures")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true", help="Create missing synthetic outputs only.")
    args = p.parse_args()
    for path, data in outputs().items():
        payload = encode(data)
        if args.record and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(payload)
        assert path.read_bytes() == payload, path
        print(path, digest(payload))


if __name__ == "__main__":
    main()
