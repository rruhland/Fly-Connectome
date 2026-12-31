"""Offline synthetic streams. The observer only receives completed public images."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns, process_time
from unittest.mock import patch

import numpy as np

from . import isolation119 as public, reversal111_hand as prior
from .reversal111_hand import app, hand, play, source, trial, delivery

ROOT = Path("artifacts/cl2119_isolation")
PLAN = ROOT/"PROTOCOL.md"


class Views(hand.queue.Latest):
    """Use the decoded exposures belonging to *latest* pairing, including misses.

    The renderer keeps up to .20 s of recent images. No synthetic empty
    references, original nearest-wrist pairing or other images may pass.
    """
    def step(self, samples):
        frames = super().step(samples)
        a, b = self.camera.pair._streams
        s, w = a.full.recent, b.full.recent
        self.images = (tuple(s[f.stamp] for f in frames if f.stamp in s),
                       tuple(w[f.wrist_stamp] for f in frames if f.wrist is not None
                             and not f.wrist_repeated and f.wrist_stamp in w))
        return frames


def wait(x, k, camera, cfg, free, observer=public.Observer):
    """No issue or movement. Score the first impulse on matched prefixes."""
    world = trial.rig.Court(x, k, np.zeros(3), **cfg)
    sensor = trial.rig.Attached(Views(camera))
    old, fresh = app.Vision(True), observer()
    dense, fixed = world.start, tuple(x[:5])
    contacts, times = [], []
    for j in range(19):
        frames = sensor.step(dense)
        q = tuple(x[:5]+np.r_[0., np.rint(world.offset[0]), 0.]*trial.s.session.TICK)
        obs = trial.s.stream.Observation(float(dense[-1, 0]), None, q, fixed, fixed,
                                         None, sensor.blade, frames, False, False, True)
        old.observe(obs)
        fresh.images = sensor.images
        start = perf_counter_ns()
        out = fresh.observe(obs)
        times.append(perf_counter_ns()-start)
        if old.first is not None:
            assert list(fresh.evidence.turn) == old.first
            assert bool(out.engage) == fresh.evidence.isolated
            break
        assert fresh.evidence is None and not out.engage
        if j < 18:
            dense = world.step(np.zeros((1, 5)), dense=True)[0]
            if free:
                contacts.extend(dense[dense[:, trial.c.CLOSING] > 0, 0].tolist())
    return dict(evidence=asdict(fresh.evidence) if fresh.evidence else None,
                first=contacts[0] if contacts else None, cue=fresh.first,
                timings=times, wait=j)


def controls(observer=public.Observer):
    src = delivery.read(prior.OUT)
    assert delivery.pins(map(Path, src["pins"])) == src["pins"]
    for old in src["rows"]:
        h, scene, j = old["height"], old["scene"], old["j"]
        if scene != "drop" and (h, scene) != (160, "fast"):
            continue
        p, k, _, cfg = source.source(0, h)
        camera = play.practice.prepare("mjpg-same", 0)[1](j)
        if scene == "fast":
            camera.case = "copy"
            dip = hand.challenge(.135+h*.001)
            def use(model, t, frame):
                return dip(model, 1.5*t, frame)
        else:
            use = hand.images.Hand.scene
        with patch.object(hand.images.Hand, "scene", use):
            row = wait(p[j], k, camera, cfg, scene == "drop", observer)
        assert (list(row["evidence"]["turn"]) if row["evidence"] else None) == old["fixed"][1]
        assert row["first"] == old["first"]
        yield dict(row, height=h, scene=scene, j=j)


def write(name, stream):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    dst = ROOT/f"{name}.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    rows = []
    for row in stream:
        rows.append(row)
        data = row["evidence"]
        sides = [(round(d["outside"], 2), round(d["center"], 2)) if (d := data[key])
                  else None for key in ("side", "wrist")] if data else None
        print(row["height"], row["scene"], row["j"], bool(row["cue"]), sides,
              round(process_time()-start, 1), flush=True)
    delivery.store(dst, dict(cpu=process_time()-start, rows=rows))


if __name__ == "__main__":
    write("controls", controls())
