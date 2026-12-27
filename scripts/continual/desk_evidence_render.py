"""CL1803. Paired optical tests on CL711 conditional side-camera reconstructions."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from . import desk_camera_score as desk, desk_cameras, desk_evidence as study, desk_marks
from . import side_mass, side_mix, side_realism as camera, side_response

MOUNTS = ("fast", "moved")


def inputs():
    return camera.pins([
        Path(__file__), study.ROOT / "PROTOCOL.md",
        *(Path(m.__file__) for m in (study, desk, desk_cameras, desk_marks, side_mass, side_mix,
                                      camera, side_response, study.camera_reuse)),
        *(desk.ROOT / f"{k}.json" for k in MOUNTS),
    ])


def snapshot(model):
    a = model.anchor
    color, radius, _ = a.setup
    return dict(key=[*color.tolist(), radius], count=model.n, w=model.weight.tolist(),
                bank=[list(model.history[p]) for p in side_response.POWERS])


def challenge(model, stamp, images):
    """Measure all images as unlabeled. No future or current detector input."""
    a = model.anchor
    prior = snapshot(model)
    forecast = side_mix.predict(a.history, stamp, a.setup[1])
    # Unlabeled reads in CL1797/1799 use Python float exponents.
    marks = {k: [None if forecast is None else side_response.locate(im, a.setup, forecast, p)
                 for p in side_response.POWERS.tolist()] for k, im in images.items()}
    for k, im in images.items():
        matched = model.read(stamp, im, None)
        for row in matched.values():
            j = side_response.POWERS.tolist().index(row["p"])
            if row["mark"] != marks[k][j]:
                raise ValueError("Does not reproduce CL1797 measurement")
    if snapshot(model) != prior:
        raise ValueError("Unlabeled challenge modified appearance memory")
    return dict(prior=prior, marks=marks, forecast=None if forecast is None else forecast.tolist())


def substitutions(frames):
    balls = [frame.ball for frame in frames]
    if any(ball is None for ball in balls) or len(frames) % 2 != 1:
        raise ValueError("Expected full integration with a midpoint")
    for k in study.KINDS[1:]:
        if k == "empty":
            current = [None] * len(frames)
        elif k == "still":
            current = [balls[len(frames)//2]] * len(frames)
        else:
            delta = np.array([.040 if k == "near" else -.040, 0., 0.])
            current = [ball+delta for ball in balls]
        yield k, [replace(f, ball=b) for f, b in zip(frames, current, strict=True)]


def ordinary(track, t, image):
    raw = track.locate(t, image)
    return raw if raw is not None else desk_marks.small_recovery(track, t, image)


def check_archive(view, expected, held, t, read):
    raw, face = view["ball"], view["face"]
    evidence = dict(table=bool(raw), face=bool(face), read=read, frame=t,
                    ratio=raw[2]/held if raw else None,
                    gap=(face[1]-raw[1])/held if face and raw else None)
    if any(expected[k] != v for k, v in evidence.items()):
        raise ValueError("CL711 side observations differ")


class Trial:
    """One genuine detection stream with two forecast histories."""
    def __init__(self, ident):
        self.ident = ident
        self.track = desk_marks.PersistentStreak()
        self.eyes = {p: side_response.Learner() for p in study.PROFILES}
        self.trials = []
        self.detections = []

    def update(self, t, images):
        image = images["genuine"]
        challenged = len(images) > 1
        if challenged:
            # Evaluate the current pixels before the ordinary mark exists.
            row = {p: challenge(eye, t, images) for p, eye in self.eyes.items()}
        raw = ordinary(self.track, t, image)
        self.detections.append(dict(stamp=t, raw=raw,
                                    hashes={k: study.hash_bytes(v.tobytes()) for k, v in images.items()}))
        if not challenged:
            for eye in self.eyes.values():
                eye.read(t, image, raw)
        else:
            for values in row.values():
                values["raw"] = raw  # for grading only
            self.trials.append(dict(stamp_ms=round(t*1000, 6), **row))
            if raw is not None:
                self.eyes["previous_centers"].anchor.history.append((t, raw[:2]))
        return raw

    def record(self, labels):
        trials = [dict(r, truth=labels[r["stamp_ms"]]) for r in self.trials]
        return dict(id=self.ident, trials=trials, detections=self.detections,
                    post={p: snapshot(eye) for p, eye in self.eyes.items()})


def render_one(mount, ident, observations, readings, archive):
    rig, sensor = desk.fixture(mount)
    world = desk.Reconstructed(observations, readings)
    stream = desk_cameras.Stream(rig, sensor, False, ident+71100)
    scenes = {name: Trial(ident) for name in camera.SCENES}
    start = float(observations[0]["frame_ms"])/1000
    times = [(start-.032*i, None) for i in range(5, 0, -1)]
    times += [(float(r["frame_ms"])/1000, r) for r in observations if float(r["read_ms"]) < 150]
    held = archive["held_px"][ident-51]
    labels = {}
    for index, (t, row) in enumerate(times):
        frames = [world(float(z)) for z in sensor.exposure(t)]
        bank = {"genuine": camera.expose(stream, frames, 0.)}
        if row is not None and study.challenged(row):
            for k, alt in substitutions(frames):
                bank[k] = camera.expose(stream, alt, 0.)
            labels[float(row["frame_ms"])] = rig.table().project(np.array([f.ball for f in frames])).mean(0).tolist()
        if not np.array_equal(bank["genuine"]["original"], stream.image(t, world)):
            raise ValueError("Original pixels changed")
        view = stream.read(t, world)
        for name, trial in scenes.items():
            detection = trial.update(t, {k: v[name] for k, v in bank.items()})
            if name == "original" and detection != view["ball"]:
                raise ValueError("Original tracker changed")
        if index == 4:
            for name, trial in scenes.items():
                for eye in trial.eyes.values():
                    if eye.anchor.setup is None:
                        raise ValueError("Synthetic held calibration unavailable")
                    if name == "original" and eye.anchor.setup[1] != held:
                        raise ValueError("Changed held reference")
        if row is not None:
            expected = archive["frames"][ident-51][index-5]
            check_archive(view, expected, held, t, float(row["read_ms"])/1000)
    return {k: v.record(labels) for k, v in scenes.items()}


def collect():
    study.verify_lock()
    cv2.setNumThreads(1)
    data, blobs = study.sources()
    film = dict(pins=inputs(), sources=blobs, cv2=cv2.__version__, numpy=np.__version__, streams={})
    for mount in MOUNTS:
        records = film["streams"][mount] = {k: [] for k in camera.SCENES}
        archive = json.loads((desk.ROOT / f"{mount}.json").read_bytes())
        for ident in range(51, 59):
            groups = [[r for r in data[key] if int(r["id"]) == ident] for key in ("optical", "readings")]
            views = render_one(mount, ident, *groups, archive)
            for name, view in views.items():
                records[name].append(view)
            print(mount, ident, "verified", flush=True)
    return film


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    study.check_or_record(study.FILM, collect(), args.record)
