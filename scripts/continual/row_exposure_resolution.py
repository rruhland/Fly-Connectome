"""CL1708. Controlled side-camera check of numerical and common timing sensitivity."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from .row_exposure import FILM, ROOT, SCANS, RowStream, desk, digest
from .row_exposure_score import RESULTS, load, lows

OUTPUT = ROOT / "resolution.json"


def render_side(ident, samples, scan, shift):
    frames, motion = [[r for r in desk.rows(name) if int(r["id"]) == ident]
                      for name in ("optical", "readings")]
    rig, sensor = desk.fixture("fast")
    table = RowStream(rig, replace(sensor, samples=samples, age=sensor.age - shift),
                      False, ident + 71100, scan)
    path = desk.Reconstructed(frames, motion)
    start = float(frames[0]["frame_ms"]) / 1000
    marks = [table.read(start - .032 * k, path)["ball"] for k in range(5, 0, -1)]
    held = np.median([m[2] for m in marks if m])
    rows = []
    for slot in frames:
        frame, read = float(slot["frame_ms"]) / 1000, float(slot["read_ms"]) / 1000
        if read > .52:
            break
        view = table.read(frame, path)
        ball, face = view["ball"], view["face"]
        gap = (face[1] - ball[1]) / held if ball and face else None
        rows.append(dict(frame=frame, read=read, gap=gap))
    return rows


def evaluate():
    cv2.setNumThreads(1)
    groups = load()
    results = {}
    schedules = {k: (s, 0.) for k, s in SCANS.items()}
    schedules.update(later=(0., .008), earlier=(0., -.008))
    for ident in (56, 57, 51, 52):
        t0 = process_time()
        by_count = results[ident] = {}
        for samples in (11, 33):
            summary = by_count[samples] = {}
            for mode, (scan, shift) in schedules.items():
                if samples == 11 and not shift:
                    rows = [r for r in groups[ident - 51][mode] if r["read"] <= .52]
                else:
                    rows = render_side(ident, samples, scan, shift)
                gaps = [r["gap"] for r in rows]
                subset = [r["gap"] for r in rows if round(1000 * r["frame"], 2) in (260.30, 292.33)]
                summary[mode] = dict(lows=lows(rows), gaps=gaps,
                                     step=subset[1] - subset[0] if ident == 56 else None)
            by_count["times"] = [[r["frame"], r["read"]] for r in rows]
        print(ident, round(process_time() - t0, 3), flush=True)
    paths = (ROOT / "RESOLUTION.md", Path(__file__), FILM, RESULTS)
    return dict(trials=results, files={p.name: digest(p.read_bytes()) for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    text = json.dumps(evaluate(), allow_nan=False, indent=2) + "\n"
    if args.record:
        with OUTPUT.open("x") as f:
            f.write(text)
    elif text != OUTPUT.read_text():
        raise ValueError("Different sensitivity result")
