"""CL1450. Optional offline Ready v3 reader with a record of prior movements."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from . import renew_stream as reader
from .pitch_stream import arm, frame, number, pitch

VERSION = "ready-pitch-history-v1"
NOTICE = reader.NOTICE + " Use one ordered clock session. Identical evidence is ambiguous."


def digest(value):
    raw = json.dumps(value, separators=(",",":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def movement(tape):
    """Canonical units for matching only. Profile.follow keeps the full values."""
    return digest([[round(ms*1000), *(round(v*1e9) for v in (*u,*q))]
                   for ms,u,q in tape])


def tape_of(data):
    """Same offsets, radians-to-degrees order and timestamps as pitch_stream."""
    start = number(data["active"])
    tape = []
    for e in data["exchanges"]:
        at = number(e["sampled"])
        if at < start:
            continue
        q = np.array(pitch(e["q"]))
        if not tape:
            q0 = q
            origin = np.array(pitch(e["ref"]))
        u = np.array(pitch(e["issued"]))
        tape.append(((at-start)*1000, tuple(u-origin), tuple(q-q0)))
    return tape


def evidence(data, motion):
    """Only consumed detections and wrist availability, independent of file labels."""
    blade = data.get("survey",{}).get("blade")
    items = zip(data["samples"], data["marks"], data["onset"]["wrist"], strict=True)
    def mark(x):
        return None if x is None else [v if v else 0. for v in x]
    optical = []
    for sample, marks, wrist in items:
        _, _, face, ball, available = frame(sample, marks, wrist, blade)
        optical.append([mark(face), mark(ball), available])
    return digest([motion,optical])


class Session:
    """Propose against the prior profile, then admit a fully validated movement."""
    def __init__(self, saved=None):
        self.arm = arm.Profile()
        self.end = None
        self.records = {}
        self.motions = {}
        if saved is None:
            return
        if not isinstance(saved,dict) or saved.get("version") != VERSION:
            raise ValueError("Expected a saved Ready pitch history with record identities")
        self.arm = arm.Profile(saved["arm"])
        if saved["end"] is not None:
            self.end = number(saved["end"])
        if not isinstance(saved["records"],list):
            raise ValueError("Invalid record list")
        for entry in saved["records"]:
            if (not isinstance(entry,list) or len(entry)!=3 or
                    not all(isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s) for s in entry)):
                raise ValueError("Invalid record identity")
            key, motion, learned = entry
            if key in self.records or self.motions.setdefault(motion,learned) != learned:
                raise ValueError("Inconsistent prior record")
            self.records[key] = (motion,learned)
        if list(self.motions.values()) != self.arm.past or bool(self.records) != (self.end is not None):
            raise ValueError("Incomplete pitch history")

    def save(self):
        return dict(version=VERSION, arm=self.arm.save(), end=self.end,
                    records=[[k,*v] for k,v in self.records.items()])

    def replay(self, data):
        # A per-record reader validates every exchange, even after expiry.
        # No long-lived state changes until the entire history is accepted.
        trial = reader.Session(self.arm.save(),learn=False)
        out = trial.replay(data)
        if out["state"] == "inactive":
            return dict(out, lesson="inactive")
        tape = tape_of(data)
        motion = movement(tape)
        key = evidence(data,motion)
        if key in self.records:
            raise ValueError("Repeated Ready record in this history")
        if self.end is not None and data["active"] <= self.end:
            raise ValueError("Expected a later activation from the same clock")
        learned = self.motions.get(motion)
        updated = self.arm
        if learned is None:
            updated = arm.Profile(self.arm.save())
            updated.follow(tape)
            learned = updated.past[-1]
            status = "learned"
        else:
            status = "repeated movement"
        self.records[key] = (motion,learned)
        self.motions[motion] = learned
        self.arm, self.end = updated, trial.end
        return dict(out, lesson=status)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--resume", type=Path, help="Earlier Ready pitch history")
    parser.add_argument("--save", type=Path, help="Write a new history file without overwriting")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        saved = json.loads(args.resume.read_bytes()) if args.resume else None
        if args.resume and not isinstance(saved,dict):
            raise ValueError("Expected a saved history")
        session = Session(saved)
        paths = sorted(args.folder.glob("*.json"))
        if not paths:
            raise ValueError("Need Ready v3 JSON records in timestamp order")
        rows = [session.replay(json.loads(path.read_bytes())) for path in paths]
        if args.save:
            payload = json.dumps(session.save(),allow_nan=False)
            with args.save.open("x") as f:
                f.write(payload+"\n")
    except (ValueError, KeyError, IndexError, TypeError, OSError, AttributeError,
            OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE, rows=rows),allow_nan=False))
        return
    print(NOTICE)
    for i,row in enumerate(rows,1):
        print(i,row["lesson"],"proposals",len(row["proposals"]))
    print("Accepted active records",len(session.records),"distinct movements",len(session.motions))


if __name__=="__main__":
    main()
