"""Native 640x480 camera feeds and image-space ball candidates, independent of the arm."""
from base64 import b64encode
from collections import deque
from pathlib import Path
import threading
import time

import cv2
import numpy as np


def detect(frame, color, previous=None):
    """Rank round components by fill, shape and proximity. Never predict through loss."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if color == "orange":
        mask = cv2.inRange(hsv, (6, 120, 88), (24, 255, 255))
    elif color == "white":
        mask = cv2.inRange(hsv, (0, 0, 180), (180, 62, 255))
    else:
        raise ValueError("Choose an orange or white ball")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if area < 65:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if not 5 <= radius <= 95 or min(x, y, 639-x, 479-y) < radius - 1:
            continue
        fill = area / (np.pi * radius ** 2)
        roundness = 4 * np.pi * area / cv2.arcLength(contour, True) ** 2
        if fill < .65 or roundness < .68:
            continue
        score = fill + roundness + min(radius, 22) / 100
        if previous:
            score += .5 * np.exp(-np.hypot(x-previous[0], y-previous[1]) / 65)
        candidates.append((score, (round(x, 1), round(y, 1), round(radius, 1))))
    return max(candidates)[1] if candidates else None


class Camera:
    """One acquisition loop per device. Consumers get the latest frame, never a FIFO."""
    def __init__(self, index, rotation=0):
        self.index, self.rotation = index, rotation
        self.lock = threading.Condition()
        self.thread = None
        self.mode = "off"
        self.latest = None
        self.error = None
        self.until = 0

    def stop(self):
        with self.lock:
            self.until = 0
            self.latest = None
            self.lock.notify_all()

    def frame(self, mode, after):
        if mode not in ("preview", "white", "orange"):
            raise ValueError("Unknown camera mode")
        with self.lock:
            self.mode = mode
            self.until = time.monotonic() + 3
            if self.thread is None:
                self.error = self.latest = None
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()
            self.lock.wait_for(lambda: self.error or (
                self.latest and self.latest[0]["stamp"] > after and self.latest[0]["mode"] == mode
            ), timeout=.7)
            if self.error:
                raise RuntimeError(self.error)
            if self.latest and self.latest[0]["mode"] == mode and time.monotonic() - self.latest[0]["stamp"] < .5:
                return self.latest[0]
            return None

    def _run(self):
        stream = None
        try:
            stream = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not stream.isOpened():
                raise RuntimeError("Camera busy or missing. Stop LeLab previews and retry.")
            stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            times = deque(maxlen=25)
            previous = last_mode = None
            while time.monotonic() < self.until:
                ok, frame = stream.read()
                now = time.monotonic()
                if not ok or frame.shape != (480, 640, 3):
                    raise RuntimeError("Expected a 640 × 480 camera frame")
                if self.rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                mode = self.mode
                if mode != last_mode or (times and now-times[-1] > .15):
                    previous = None
                times.append(now)
                previous = detect(frame, mode, previous) if mode != "preview" else None
                last_mode = mode
                fps = (len(times)-1)/(now-times[0]) if len(times)>1 else 0
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
                if not ok:
                    raise RuntimeError("Camera encoding failed")
                meta = dict(stamp=now, fps=round(fps, 1), mode=mode, ball=previous,
                            jpeg=b64encode(jpeg).decode("ascii"))
                with self.lock:
                    if time.monotonic() < self.until:
                        self.latest = meta, frame
                        self.lock.notify_all()
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.lock.notify_all()
        finally:
            if stream is not None:
                stream.release()
            with self.lock:
                self.thread = self.latest = None
                self.lock.notify_all()


def save_pair(cameras, kind, root=Path("runs/visibility")):
    if kind not in ("held", "empty"):
        raise ValueError("Unknown scene")
    rows = []
    for camera in cameras:
        with camera.lock:
            if not camera.latest or time.monotonic() - camera.latest[0]["stamp"] > .5:
                raise ValueError("Both cameras need fresh frames")
            rows.append(camera.latest)
    folder = root / kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.time_ns()}.npy"
    with path.open("xb") as output:
        np.save(output, np.stack([frame[:, :, ::-1] for _, frame in rows]), allow_pickle=False)
    return dict(file=path.as_posix(), skew_ms=round(1000*abs(rows[0][0]["stamp"]-rows[1][0]["stamp"])))
