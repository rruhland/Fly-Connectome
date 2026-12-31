"""CL1954. Matched boot and first-half-second recordings at three camera phases."""
from dataclasses import asdict, replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import field_cameras_score as study
from .field_cameras_score import ROOT, court, cameras, dumps


def prepare():
    import cv2
    cv2.setNumThreads(1)
    # At phase offsets A and B use a fixed cadence. Keep wrist 8 ms after side.
    settings = {"original": (cameras.SIDE, cameras.WRIST)}
    for key, phase in (("A", .002), ("B", .018)):
        settings[key] = tuple(replace(c, phase_s=phase+k*.008, skip_probability=0., jitter_s=0.)
                              for k, c in enumerate((cameras.SIDE, cameras.WRIST)))
    old = ROOT / "frames.json.gz"
    records = {(r["lane"], r["view"]): r for r in json.loads(gzip.decompress(old.read_bytes()))}
    paths = [old, ROOT / "summary.json", ROOT / "FEEDBACK.md",
             Path(__file__).resolve().relative_to(Path.cwd())]
    previous = json.loads(paths[1].read_bytes())["pins"]
    for path, stamp in previous.items():
        if path != study.DESK and sha256(Path(path).read_bytes()).hexdigest() != stamp:
            raise ValueError(f"Prerequisite changed {path}")
    rows = []
    for name, start, dense in study.traces(paths):
        contacts = court.contacts(dense)
        impact = None if not len(contacts) or name == "held" else contacts[0][3]
        times = np.r_[start[court.TIME], dense[:15, -1, court.TIME]]
        for label, rig in study.RIGS.items():
            prior = records[(name, label)]
            for key, (side, wrist) in settings.items():
                row = dict(lane=name, view=label, phase=key, first=impact, times=times)
                for mode in ("proxy", "mjpg"):
                    c = cameras.Cameras(prior["seed"], mode=mode, rig=rig, side=side, wrist=wrist)
                    batches = [[asdict(f) for f in c.step(start)]]
                    if key == "original":
                        np.testing.assert_allclose(c.blade, prior[mode]["blade"], rtol=0, atol=0)
                        saved = prior[mode]["frames"]
                        batches.extend([{k: v for k, v in e.items() if k != "now"}
                                        for e in saved if e["now"] == t] for t in times[1:])
                    else:
                        batches.extend([asdict(f) for f in c.step(x)] for x in dense[:15])
                    row[mode] = dict(blade=c.blade, batches=batches)
                for a, b in zip(row["mjpg"]["batches"], row["proxy"]["batches"], strict=True):
                    if [x["stamp"] for x in a] != [x["stamp"] for x in b]:
                        raise ValueError("Camera clocks disagree")
                rows.append(row)
    return dict(rows=rows, pins={str(p): sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    data = dumps(prepare())
    if sys.argv[1:] == ["--json"]:
        sys.stdout.buffer.write(data)
    elif gzip.decompress((ROOT / "pairs.json.gz").read_bytes()) != data:
        raise ValueError("Paired camera replay differs")
    else:
        print("Verified independent phases and common clocks")
