"""CL1708. Rolling shutter on the public CL711 conditional reconstruction, offline only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from time import process_time

import cv2
import numpy as np

from . import desk_camera_score as desk
from . import desk_cameras as cam

ROOT = Path("artifacts/cl1708_row_exposure")
ARCHIVE = desk.ROOT / "fast.json"
FILM = ROOT / "views.json.gz"
SCANS = {"global": 0., "top": .032, "bottom": -.032}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pins():
    paths = [ARCHIVE, ROOT / "PROTOCOL.md", Path(__file__)]
    paths.extend(Path(__file__).with_name(n + ".py")
                 for n in ("desk_cameras", "desk_camera_score", "desk_marks"))
    out = {p.name: digest(p.read_bytes()) for p in paths}
    for name in ("readings.csv", "optical.csv"):
        out[desk.SOURCE + name] = digest(subprocess.check_output(["git", "show", desk.SOURCE + name]))
    return out


def schedule(sensor, scan, rows=480):
    """Weight consecutive exposure bins by overlap with each row's shifted box."""
    if (rows < 2 or sensor.shutter <= 0 or sensor.samples <= 0
            or sensor.age < (sensor.shutter + abs(scan)) / 2):
        raise ValueError("Invalid sampling or exposure after camera stamp")
    step = sensor.shutter / sensor.samples
    shift = np.linspace(-.5, .5, rows) * scan / step
    extra = int(np.ceil(abs(scan) / (2 * step)))
    for i in range(-extra, sensor.samples + extra):
        weights = np.maximum(0., np.minimum(i + 1, shift + sensor.samples) - np.maximum(i, shift))
        offset = sensor.shutter * ((i + .5) / sensor.samples - .5)
        yield offset, weights.astype(np.float32)


class RowStream(cam.Stream):
    def __init__(self, rig, sensor, wrist, seed, scan):
        super().__init__(rig, sensor, wrist, seed)
        self.bins = []
        for offset, weights in schedule(sensor, scan):
            # Original raw rows become columns after the gripper camera's left turn.
            # Split the contiguous plateau from up to two fractional edges.
            kind = (weights > 0).astype(int) + (weights == 1)
            bounds = np.r_[0, np.flatnonzero(np.diff(kind)) + 1, len(kind)]
            bands = []
            for a, b in zip(bounds, bounds[1:]):
                if not kind[a]:
                    continue
                axis = np.s_[:, a:b] if wrist else np.s_[a:b, :]
                w = weights[a:b].reshape((1, -1, 1) if wrist else (-1, 1, 1))
                bands.append((axis, None if kind[a] == 2 else w))
            self.bins.append((offset, bands))

    def image(self, stamp, sample):
        total = np.zeros(self.background.shape, np.float32)
        for offset, bands in self.bins:
            frame = sample(float(stamp - self.sensor.age + offset))
            camera = self.rig.wrist(frame) if self.wrist else self.rig.table()
            im = self.background.copy()
            cam.paint(im, camera, self.rig, frame)
            for axis, w in bands:
                if w is None:
                    cv2.accumulate(im[axis], total[axis])
                else:
                    total[axis] += im[axis] * w

        # Identical CL711 gain, camera noise and codec after integration.
        total *= self.sensor.gain / self.sensor.samples
        frame = cv2.convertScaleAbs(total)
        noise = np.roll(self.noise, 23 * self.index, axis=0)
        frame = cv2.add(frame, cv2.merge([noise] * 3), dtype=cv2.CV_8U)
        frame = cv2.GaussianBlur(frame, (5, 5), 1.15)
        raw = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if self.wrist else frame
        assert raw.shape == (480, 640, 3)
        ok, packet = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, self.sensor.quality])
        if not ok:
            raise ValueError("MJPG encode failed")
        sensed = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        return cv2.rotate(sensed, cv2.ROTATE_90_COUNTERCLOCKWISE) if self.wrist else sensed


def playback(ident, frames, readings, scan):
    rig, sensor = desk.fixture("fast")
    seed, period = ident + 71100, .032
    rng = np.random.default_rng(seed)
    table = RowStream(rig, sensor, False, seed, scan)
    hand = RowStream(rig, sensor, True, seed + 10, scan)
    world = desk.Reconstructed(frames, readings)
    start = float(frames[0]["frame_ms"]) / 1000
    pause = [table.read(start - period * k, world)["ball"] for k in range(5, 0, -1)]
    radius = [x[2] for x in pause if x]
    held = float(np.median(radius)) if radius else None
    wrist_time = start + rng.uniform(-period, 0.) - period
    latest = None
    records = []
    for slot in frames:
        frame = float(slot["frame_ms"]) / 1000
        read = float(slot["read_ms"]) / 1000
        view = table.read(frame, world)
        while wrist_time + .001 <= read:
            latest = hand.read(wrist_time, world)
            wrist_time += period + rng.normal(0., .001)
        ball, face = view["ball"], view["face"]
        ratio = ball[2] / held if ball and held else None
        gap = (face[1] - ball[1]) / held if face and ball and held else None
        wrist = bool(latest and read - latest["stamp"] <= .068 and latest["ball"])
        records.append(dict(read=read, frame=frame, table=bool(ball), wrist=wrist,
                            face=bool(face), ratio=ratio, gap=gap))
    return records, held


def render():
    cv2.setNumThreads(1)
    frames, readings = desk.rows("optical"), desk.rows("readings")
    archived = json.loads(ARCHIVE.read_bytes())
    result = dict(inputs=pins(), opencv=cv2.__version__, numpy=np.__version__, modes={})
    for mode, scan in SCANS.items():
        t0 = process_time()
        pairs = [playback(i, [f for f in frames if int(f["id"]) == i],
                          [r for r in readings if int(r["id"]) == i], scan) for i in range(51, 59)]
        groups, held = map(list, zip(*pairs))
        if mode == "global" and (groups != archived["frames"] or held != archived["held_px"]):
            raise ValueError("Simultaneous renderer disagrees with original CL711 records")
        result["modes"][mode] = dict(scan_s=scan, frames=groups, held_px=held)
        print(mode, f"{process_time() - t0:.2f} CPU seconds", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = json.dumps(render(), allow_nan=False, separators=(",", ":")).encode()
    if args.record:
        with FILM.open("xb") as f:
            f.write(gzip.compress(data, mtime=0))
    elif data != gzip.decompress(FILM.read_bytes()):
        raise ValueError("Re-render disagrees with saved views")
