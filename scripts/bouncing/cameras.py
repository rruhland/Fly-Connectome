"""Native 640x480 camera feeds and image-space ball candidates, independent of the arm."""
from base64 import b64encode
from collections import deque
from pathlib import Path
import threading
import time

import cv2
import numpy as np


def detect(frame, color, previous=None, *, dim=False):
    """Rank round components by fill, shape and proximity. Never predict through loss."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if color == "orange":
        # Separate the brighter ball from a touching red paddle in the
        # short-exposure stream, including the shaded bottom of the ball.
        mask = cv2.inRange(hsv, (3, 120, 96) if dim else (6, 120, 88), (24, 255, 255))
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
        if not (10 if dim and color == "orange" else 5) <= radius <= 95 or min(x, y, 639-x, 479-y) < radius - 1:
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
        self.fast = True
        self.samples = deque(maxlen=12)

    def stop(self):
        with self.lock:
            self.until = 0
            self.latest = None
            self.samples.clear()
            self.lock.notify_all()

    def frame(self, mode, after, fast=True):
        if mode not in ("preview", "white", "orange"):
            raise ValueError("Unknown camera mode")
        with self.lock:
            self.mode = mode
            self.fast = fast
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
            if self.latest and self.latest[0]["mode"] == mode and time.perf_counter() - self.latest[0]["stamp"] < .5:
                return self.latest[0]
            return None

    def _run(self):
        stream = None
        manual = False
        try:
            stream = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not stream.isOpened():
                raise RuntimeError("Camera busy or missing. Stop LeLab previews and retry.")
            stream.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            stream.set(cv2.CAP_PROP_FPS, 30)
            original = stream.get(cv2.CAP_PROP_EXPOSURE)
            fast = None
            # Lift the preview shadows separately from the detector. Strong gains
            # on the orange channel would clip the ball and change its hue.
            lift = np.clip(255*(np.arange(256)/48)**.62, 0, 255).astype(np.uint8)
            times = deque(maxlen=45)
            previous = last_mode = None
            while time.monotonic() < self.until:
                if fast != self.fast:
                    fast = self.fast
                    if fast:
                        manual = stream.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
                        stream.set(cv2.CAP_PROP_EXPOSURE, -5)
                    elif manual:
                        stream.set(cv2.CAP_PROP_EXPOSURE, original)
                        stream.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                        manual = False
                    times.clear()
                    previous = None
                ok, frame = stream.read()
                now = time.perf_counter()
                if not ok or frame.shape != (480, 640, 3):
                    raise RuntimeError("Expected a 640 × 480 camera frame")
                if self.rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                mode = self.mode
                if mode != last_mode or (times and now-times[-1] > .15):
                    previous = None
                times.append(now)
                dim = fast and frame[::12, ::12].mean() < 24
                image = frame
                if dim:
                    smooth = cv2.GaussianBlur(frame, (7, 7), 1.65)
                    image = cv2.LUT(frame, lift)
                    source = cv2.convertScaleAbs(smooth, alpha=4) if mode == "orange" else image
                else:
                    source = frame
                previous = detect(source, mode, previous, dim=dim) if mode != "preview" else None
                last_mode = mode
                fps = (len(times)-1)/(now-times[0]) if len(times)>1 else 0
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
                if not ok:
                    raise RuntimeError("Camera encoding failed")
                meta = dict(stamp=now, fps=round(fps, 1), mode=mode, ball=previous, fast=fast,
                            jpeg=b64encode(jpeg).decode("ascii"))
                with self.lock:
                    if time.monotonic() < self.until:
                        self.latest = meta, frame
                        self.samples.append((now, mode, fast, previous))
                        self.lock.notify_all()
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self.lock.notify_all()
        finally:
            if stream is not None:
                if manual:
                    stream.set(cv2.CAP_PROP_EXPOSURE, original)
                    stream.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                stream.release()
            with self.lock:
                self.thread = self.latest = None
                self.samples.clear()
                self.lock.notify_all()


def save_pair(cameras, kind, root=Path("runs/visibility")):
    if kind not in ("held", "empty"):
        raise ValueError("Unknown scene")
    rows = []
    for camera in cameras:
        with camera.lock:
            if not camera.latest or time.perf_counter() - camera.latest[0]["stamp"] > .5:
                raise ValueError("Both cameras need fresh frames")
            rows.append(camera.latest)
    folder = root / kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.time_ns()}.npy"
    with path.open("xb") as output:
        np.save(output, np.stack([frame[:, :, ::-1] for _, frame in rows]), allow_pickle=False)
    return dict(file=path.as_posix(), skew_ms=round(1000*abs(rows[0][0]["stamp"]-rows[1][0]["stamp"])))
