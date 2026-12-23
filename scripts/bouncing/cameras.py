"""Native 640x480 camera feeds and image-space ball candidates, independent of the arm."""
from base64 import b64encode
from collections import deque
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from scripts.continual.bounce_view import Rebound
from scripts.continual.bounce_survey import blade
from scripts.continual.bounce_mount import outline
from .appearance import Appearance


class Track:
    """Local view only. Never insert forecast samples into camera measurements."""
    def __init__(self):
        self.view = Rebound()
        self.appearance = Appearance(ellipses=True, rescue=True, dim=True)
        self.last = None
        self.seen = None
        self.fixed = None
        self.still = 0
        self.hit_radius = None

    def sample(self, stamp, ball, center=None):
        if center is not None and self.fixed is not None and np.linalg.norm(
                np.subtract(center,self.fixed)) > 10:
            self.view = Rebound()
            self.fixed = None
            self.still = 0
        if ball is not None:
            if self.last is not None and (abs(np.log(ball[2]/self.last[2])) > .55 or
                    (stamp-self.seen > .11 and
                     np.linalg.norm(np.subtract(ball[:2],self.last[:2])) > 12*self.last[2])):
                self.view = Rebound()
                self.fixed = None
                self.still = 0
            # Gravity applies only in free flight. Forcing a ballistic fit
            # through a resting ball can create a train of false impacts.
            quiet = (self.last is not None and stamp-self.seen <= .11 and
                     np.linalg.norm(np.subtract(ball[:2],self.last[:2])) < .25*ball[2])
            self.still = self.still+1 if quiet else 0
            if self.still >= 2 or (quiet and self.view.impulse is not None):
                self.view.break_track()
            self.last, self.seen = ball, stamp
        view = self.view
        old = view.contacts
        state = view.observe(stamp, ball)
        if view.contacts > old:
            self.hit_radius = ball[2]
        line = None
        if view.last_hit is not None and center is not None:
            if self.fixed is None:
                self.fixed = np.array(center)
            if ball and np.linalg.norm(view.contact-center) < 3*ball[2]:
                scale = -9.81*view.gravity/(view.gravity@view.gravity)
                line = dict(hit=view.last_hit,origin=view.contact.tolist(),
                            scale=scale.tolist(),radius=self.hit_radius)
        ahead = view.predict(stamp+.05) if ball and view.gravity is not None and not self.still else None
        return dict(arc=view.gravity is not None, reversals=view.contacts,
                    state=state, line=line, ahead=None if ahead is None else ahead.round(1).tolist())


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


LIFT = np.clip(255*(np.arange(256)/48)**.62, 0, 255).astype(np.uint8)


def preview(frame,fast):
    dim = fast and frame[::12, ::12].mean() < 24
    return (cv2.LUT(frame,LIFT) if dim else frame),dim


def monitor(frame,fast,now,fps,mode,track,previous):
    image, dim = preview(frame,fast)
    if dim:
        smooth = cv2.GaussianBlur(frame, (7, 7), 1.65)
        source = cv2.convertScaleAbs(smooth, alpha=4) if mode in ("orange","auto") else image
    else:
        source = frame
    if mode == "auto":
        previous = track.appearance.locate(source)
    else:
        previous = detect(source, mode, previous, dim=dim) if mode != "preview" else None
    face = outline(source[:,:,::-1]) if mode != "preview" else None
    center = (face[0] if face is not None else
              blade(source[:,:,::-1]) if mode != "preview" else None)
    vision = track.sample(now, previous, center)
    vision["detector"] = "vision11" if mode == "auto" else mode
    vision["blade"] = None if center is None else center.round(2).tolist()
    vision["shape"] = None if face is None else face[1].round(3).tolist()
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    if not ok:
        raise RuntimeError("Camera encoding failed")
    meta = dict(stamp=now, fps=round(fps, 1), mode=mode, ball=previous, fast=fast,
                vision=vision, jpeg=b64encode(jpeg).decode("ascii"))
    return meta


class Camera:
    """One acquisition loop per device. Consumers get the latest frame, never a FIFO."""
    def __init__(self, index, rotation=0, *, native=False):
        self.native = native
        self.index, self.rotation = index, rotation
        self.lock = threading.Condition()
        self.thread = None
        self.mode = "off"
        self.latest = None
        self.error = None
        self.until = 0
        self.fast = True
        self.samples = deque(maxlen=12)
        self.track_log = deque(maxlen=360)

    def stop(self):
        with self.lock:
            self.until = 0
            self.latest = None
            self.samples.clear()
            self.track_log.clear()
            self.lock.notify_all()

    def frame(self, mode, after, fast=True):
        if mode not in ("preview", "white", "orange", "auto"):
            raise ValueError("Unknown camera mode")
        with self.lock:
            self.mode = mode
            self.fast = fast
            self.until = time.monotonic() + 3
            if self.thread is None:
                self.error = self.latest = None
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()
            def fresh():
                if not self.latest:
                    return False
                row = self.latest[0]
                return (row["stamp"] > after and row["mode"] == mode
                        and (not self.native or row["fast"] == fast))
            self.lock.wait_for(lambda: self.error or fresh() or not self.until, timeout=.7)
            if self.error:
                raise RuntimeError(self.error)
            if self.native and not fresh():
                return None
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
                    last_mode = None
                ok, frame = stream.read()
                now = time.perf_counter()
                if not ok or frame.shape != (480, 640, 3):
                    raise RuntimeError("Expected a 640 × 480 camera frame")
                if self.rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                mode = self.mode
                if mode != last_mode or (times and now-times[-1] > .15):
                    previous = None
                    if not self.native:
                        track = Track()
                times.append(now)
                last_mode = mode
                fps = (len(times)-1)/(now-times[0]) if len(times)>1 else 0
                if self.native:
                    # Only Ready consumes this image. Publish before detection
                    # so capture can continue even when inference falls behind.
                    image, _ = preview(frame,fast)
                    meta = dict(stamp=now, fps=round(fps,1), mode=mode, fast=fast, image=image)
                else:
                    meta = monitor(frame,fast,now,fps,mode,track,previous)
                    previous = meta["ball"]
                with self.lock:
                    if time.monotonic() < self.until:
                        self.latest = meta, frame
                        if not self.native:
                            self.track_log.append(dict(stamp=now, mode=mode, fast=fast, ball=previous,
                                                       **meta["vision"]))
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
                self.track_log.clear()
                self.lock.notify_all()


def recent_tracks(cameras):
    now = time.perf_counter()
    rows = []
    for camera in cameras:
        with camera.lock:
            rows.append([r for r in camera.track_log if 0 <= now-r["stamp"] <= 10])
    if not any(rows):
        raise ValueError("Start cameras first")
    return dict(table=rows[0], arm=rows[1])


def save_tracks(cameras, root=Path("runs/visibility/tracks")):
    tracks = recent_tracks(cameras)
    root.mkdir(parents=True,exist_ok=True)
    path = root / f"{time.time_ns()}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(tracks,out,allow_nan=False)
    return dict(file=path.as_posix(), samples=sum(map(len,tracks.values())))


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
