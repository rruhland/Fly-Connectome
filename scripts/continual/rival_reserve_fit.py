"""CL2006. Practice the existing optical rear movement from a shared stance."""
from pathlib import Path
import json

import numpy as np

from . import rally_rebuild_teacher as teacher, rival_center_support as support

ROOT = Path("artifacts/cl2006_rival_reserve")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "b8d5acb286de04592f5bc4d22827e07856faaa343ff7e1db711701bcd50618ca"
BANK = ROOT/"ready.npz"
META = ROOT/"practice.json"


def stance(keys, codes):
    # Near-center high returns from both wings, four reads before their learned meeting.
    relevant = (abs(keys[:, 0]) < .20) & (keys[:, 1] > 1.16)
    if not relevant.any():
        raise ValueError("Missing near-center prior practice")
    q = codes[relevant, :5]-4.*codes[relevant, 5:10]
    return np.median(q, axis=0)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not BANK.exists() and not META.exists() and teacher.pins([PLAN])[str(PLAN)] == LOCK
    files = {Path(__file__), PLAN, teacher.BANK, BANK, Path(support.__file__)}
    support.load(files)
    with np.load(teacher.BANK) as old, np.load(support.BANK) as fast, np.load(teacher.SHIFT) as origin:
        start = stance(old["keys"], old["codes"])
        keys = fast["keys"]
        shift = origin["shift"]
    arm = body.Arm()
    limits = np.asarray(teacher.read(teacher.CUTS)["limits"])
    codes = np.vstack([teacher.fit(arm, shift, limits, start, x) for x in np.array_split(keys, 24)])
    assert np.isfinite(codes).all()
    with BANK.open("xb") as stream:
        np.savez_compressed(stream, keys=keys, codes=codes[:, :11], start=start)
    report = dict(n=len(keys), start=start.tolist(), pins=teacher.pins(files), cpu=teacher.cpu())
    META.write_text(json.dumps(report, indent=2)+"\n")
    print(report["n"], start, teacher.cpu())


def load(files):
    pins = json.loads(META.read_bytes())["pins"]
    if teacher.pins(pins) != pins:
        raise ValueError("Changed practice")
    files.update({META, *map(Path, pins)})
    with np.load(BANK) as d:
        return d["start"], (d["keys"], d["codes"])


if __name__ == "__main__":
    run()
