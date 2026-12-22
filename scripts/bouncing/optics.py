"""Read-only drop geometry. All coordinates relative to a ball at blade contact."""
from collections import deque
import json
from pathlib import Path

import cv2
import numpy as np


class Wrist:
    """Provisional 40 mm ball estimate from the Sandbox wrist profile."""
    def __init__(self, path=Path("../SO-101-Sandbox/config/this-arm/follow-camera-2026-11-10.json")):
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
        if not profile["accepted"] or profile["image_size"] != [640, 480]:
            raise ValueError("Check wrist camera profile")
        self.k = np.array(profile["camera_matrix"])
        self.dist = np.array(profile["distortion"])
        self.rotation = np.array(profile["rotation"]) @ np.diag([1, -1, -1])
        self.offset = np.array(profile["offset"])

    def estimate(self, ball, q, rotation):
        from scipy.spatial.transform import Rotation
        x, y, r = ball
        if rotation == 180:
            x, y = 639-x, 479-y
        marks = np.array([[x,y], [x+r,y], [x-r,y], [x,y+r], [x,y-r]], float)
        rays = cv2.undistortPoints(marks, self.k, self.dist).reshape(-1, 2)
        rays = np.column_stack((rays, np.ones(5)))
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        sine = np.median(np.linalg.norm(np.cross(rays[0], rays[1:]), axis=1))
        if not .025 < sine < .45:
            raise ValueError("Ball size outside wrist range")
        point = self.offset + self.rotation @ (rays[0] * (.020 / sine))
        # SO-101 calibrated URDF, from Rotation to Wrist_Roll. Base faces +Y.
        origins = [(-2,0,1), (-1,-1,0), (0,0,1), (0,0,-1), (1,0,2)]
        frame = Rotation.from_euler("z", np.pi/2)
        for angles, value in zip(origins, q[:5], strict=True):
            frame *= Rotation.from_euler("xyz", np.array(angles)*np.pi/2) * Rotation.from_euler("z", value)
        return frame.apply(point - [-.0079, -.000218, -.177]) - [0., 0., .026]


class DropLine:
    """Two image lines with perspective correction. Valid only at the captured pose."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.points = []
        self.q = self.key = self.error_mm = None
        self.recent = deque(maxlen=10)

    def check(self, q, key):
        if self.points and self.key != key:
            raise ValueError("Match the saved ball color and exposure")
        if self.points and np.max(np.abs(q-self.q)) > np.deg2rad(1):
            raise ValueError("Return to the reference pose")

    def save(self, devices, path=Path("runs/shadow/drop-line.json")):
        if self.error_mm is None:
            raise ValueError("Complete the midpoint check first")
        data = dict(version=1, devices=devices, q=self.q.tolist(), key=self.key,
                    points=np.asarray(self.points).tolist())
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
        temp.replace(path)

    @classmethod
    def load(cls, devices, path=Path("runs/shadow/drop-line.json")):
        data = json.loads(path.read_text(encoding="utf8"))
        if data["devices"] != devices or data["version"] != 1:
            raise ValueError("Check the camera order and rotation")
        obj = cls()
        obj.q, obj.key = np.asarray(data["q"], float), tuple(data["key"])
        points = np.asarray(data["points"], float)
        if (obj.q.shape != (6,) or points.shape != (3,2,3)
                or not np.isfinite(points).all() or not np.isfinite(obj.q).all()):
            raise ValueError("Invalid drop reference")
        for point in points:
            obj.add(point)
        return obj

    def capture(self, now):
        window = [row for row in self.recent if now-row[0] <= .65]
        if len(window) < 6 or now-window[-1][0] > .14:
            raise ValueError("Hold the ball still in both views for half a second")
        _, pixels, poses, keys = zip(*window)
        if len(set(keys)) != 1 or np.max(np.ptp(poses, axis=0)) > np.deg2rad(1):
            raise ValueError("Keep the pose and camera settings fixed")
        point = np.median(pixels, axis=0)
        if np.count_nonzero(np.max(np.abs(pixels-point), axis=(1,2)) <= 5) < 6:
            raise ValueError("Ball marker moved. Hold still and retry.")
        if not self.points:
            self.q, self.key = np.median(poses, axis=0), keys[-1]
        self.add(point)
        self.recent.clear()

    def add(self, point):
        if len(self.points) == 1:
            if np.min(np.linalg.norm((point-self.points[0])[:, :2], axis=1)) < 24:
                raise ValueError("Need 10 cm of vertical travel visible in each view")
        elif len(self.points) == 2:
            heights = self.heights(point)
            error = np.max(np.abs(heights-.05))*1000
            if error > 10:
                raise ValueError(f"Midpoint off by {error:.0f} mm. Recheck height or reset.")
            self.error_mm = round(float(error), 1)
        elif len(self.points) >= 3:
            raise ValueError("Reset before measuring again")
        self.points.append(point)

    def heights(self, pixels):
        a, b = self.points[:2]
        line = (b-a)[:, :2]
        offset = (pixels-a)[:, :2]
        fraction = (offset*line).sum(1)/(line*line).sum(1)
        # Apparent radius is inversely proportional to depth.
        radius = a[:, 2] + fraction*(b-a)[:, 2]
        if (np.any(radius < 4) or np.max(np.abs(pixels[:, 2]/radius-1)) > .3
                or np.any(np.linalg.norm(offset-line*fraction[:, None], axis=1) > .65*radius)):
            raise ValueError("Ball outside the calibrated drop line")
        z = .1*fraction*b[:, 2]/radius
        if np.ptp(z) > .03 or np.min(z) < -.035 or np.max(z) > .22:
            raise ValueError("Check both views and drop height")
        return z


def learned_height(cameras, stamp, key, pixels):
    """Use two independent observed reversals at the visible blade.

    Optical training uses the original unsynchronized detections only.
    Read the most recent estimate available at the paired timestamp.
    The output assumes vertical motion over a stationary paddle.
    """
    heights, hits = [], []
    for cam,p in zip(cameras,pixels,strict=True):
        with cam.lock:
            row = next((r for r in reversed(cam.track_log) if r["stamp"] <= stamp),None)
        if (not row or stamp-row["stamp"] > .075 or
                (row["mode"],row["fast"]) != key or not row.get("line")):
            return None
        line = row["line"]
        hits.append(line["hit"])
        up = np.array(line["scale"])
        displacement = p[:2]-line["origin"]
        h = float(displacement@up)
        transverse = displacement-up*h/(up@up)
        if (not -.035 <= h <= .32 or np.linalg.norm(transverse)>1.5*p[2] or
                not .7 <= p[2]/line["radius"] <= 1.4):
            return None
        heights.append(h)
    if len(hits)!=2 or np.ptp(hits)>.06 or np.ptp(heights)>.03:
        return None
    return float(np.mean(heights))


def pairs(cameras, after):
    """Bracket real wrist samples with tabletop arrivals. Never reuse a lost detection."""
    samples = []
    for cam in cameras:
        with cam.lock:
            samples.append(list(cam.samples))
    table, wrist = samples
    for t, mode, fast, ball in wrist:
        if t <= after or not table or t > table[-1][0]:
            continue
        key = mode, fast
        pair = None
        for a, b in zip(table, table[1:]):
            if (a[0] <= t <= b[0] and 0 < b[0]-a[0] < .075
                    and a[1:3] == b[1:3] == key and a[3] and b[3] and ball):
                part = (t-a[0])/(b[0]-a[0])
                pair = np.array([(1-part)*np.array(a[3])+part*np.array(b[3]), ball])
                break
        yield t, key, pair
