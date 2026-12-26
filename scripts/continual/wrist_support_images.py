"""CL1428. Reconstruct paired wrist pictures in a serial optical evaluator only."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch

import cv2
import numpy as np

from . import wrist_queue as prior, support_witness_images as pairs, release_identity

ROOT = Path("artifacts/cl1428_wrist_support")
KIND = ("drop", "retreat", "nudge", "hidden", "gravity", "swap30", "lost", "coast")
panel, slow = prior.scene, prior.slow
scene = panel.scene
optics = scene.OPTICS
SOURCE = "a94a98205b5704ba67e530ab14cb444c73fa0f5b804e9dcfb7fc5a49313fdb91"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def calibration(rig, sensor, seed, sample):
    frame = replace(sample(-1.), ball=None, fingers=None)
    return optics.Stream(rig, sensor, True, seed+200000).image(-1., lambda t: frame)


def save(cache, row, at, images, empty):
    """Extract just the first and last five-pair locks, plus current wrist image."""
    summary = {k: row[k] for k in ("seed", "kind", "deadline", "digests")}
    summary.update(at=at)
    if at is None:
        return summary
    tracker = release_identity.Locks()
    history = []
    for j, d in enumerate(row["frames"]):
        g = d["gate"]
        if tracker.observe(g["read"], g["stamp"], d["ball"], d["face"], d["wrist"]):
            history.append(j)
        if g["allowed"]:
            assert g["read"] == at
            break
    else:
        raise ValueError("Decision without clearance")
    stamps = [row["frames"][i]["wrist"] for q in (history[0], history[-1])
              for i in range(q-4, q+1)] + [d["wrist"]]
    assert all(w["stamp"]+.001 <= at for w in stamps)
    key = f"{row['seed']}-{row['kind']}.npz"
    np.savez(cache/key, empty=empty, pictures=[images[w["stamp"]] for w in stamps])
    summary.update(key=key, stamps=stamps, empty=sha256(empty.tobytes()).hexdigest())
    return summary


def reconstruct(cache, row, expected):
    """Indexed CL1423 exposures. Verify the entire replayed wrist video digest."""
    at = prior.replay(row["frames"], row["events"], False)["at"]
    assert at == expected
    images = {}
    if at is None:
        return save(cache, row, at, images, None)
    seed = row["seed"]
    offer = panel.render.Offer(seed, row["kind"])
    j = seed - 87201
    polygon = optics.polygon

    def gray(image, points, color):
        if j & 4 and color == (108, 126, 154):
            color = (129, 129, 129)
        polygon(image, points, color)

    with scene.view((j+j//4) % 4, 8720+3*j), patch.object(optics, "polygon", gray):
        rig, sensor = panel.sim.motor.prior.rig_for(("roll", "slow")[j % 2], True)
        offer.rig = rig
        empty = calibration(rig, sensor, seed, offer.sample)
        stream = optics.Stream(rig, sensor, True, seed+1)
        h = sha256()
        for e in row["events"]:
            t = e["stamp"]
            im = stream.image(t, offer.sample)
            stream.index += 1
            offer.overlay(1, t, im)
            h.update(im.tobytes())
            images[t] = im
        assert h.hexdigest() == row["digests"][1]
    return save(cache, row, at, images, empty)


def fresh(cache, i, kind, model, cost):
    seed = 142801+i
    images, log, frames, empty = {}, [], [], []
    background = optics.background

    def wall(wrist):
        if wrist and i & 2:
            return scene.texture(14280+i)[:640, :480].copy()
        return background(wrist)

    class Record(optics.Stream):
        def image(self, stamp, sample):
            im = super().image(stamp, sample)
            if stamp > -1.:
                frames.append([int(self.wrist), stamp, sha256(im.tobytes()).hexdigest()])
                if self.wrist:
                    if not empty:
                        empty.append(calibration(self.rig, self.sensor, seed, sample))
                    images[stamp] = im
            return im

    # Same slow camera protocol as CL1423. CL824 supplies the paired occlusion.
    with (patch.object(slow.base, "FIRST", seed-9*(i % 2)), slow.capture(log, True),
          panel.host.delivery(cost), patch.object(optics, "background", wall),
          patch.object(optics, "Stream", Record), patch.object(panel.render, "Offer", pairs.Offer)):
        row = panel.fresh(seed, kind, model)
    events = log[0]["events"]
    at = prior.replay(row["frames"], events, False)["at"]
    out = save(cache, row, at, images, empty[0])
    if kind in ("lost", "coast"):
        out["camera"] = frames
    return out


def generate(cache):
    start = process_time()
    cv2.setNumThreads(1)
    cache.mkdir(parents=True, exist_ok=False)
    src = prior.ROOT/"results.json"
    assert digest(src) == SOURCE
    old = json.loads(src.read_text())
    target = {(r["seed"], r["kind"]): r["latest"]["at"] for r in old["challenge"]}
    residual = panel.sim.play.desk.residual
    model = residual.fit(residual.pairs()[:4], False)
    cost = json.loads(panel.host.CAL.read_text())["cutoff_ms"]
    files = {ROOT/"PROTOCOL.md", Path(__file__), src, panel.host.CAL, residual.source.ROOT/"fast.json"}
    for i in range(8):
        name = prior.ROOT/f"part-{i}.json.gz"
        files.add(name)
        assert digest(name) == old["pins"][str(name)]
        archive = [reconstruct(cache, r, target[r["seed"], r["kind"]]) for r in slow.archive.read(name)]
        novel = [fresh(cache, i, k, model, cost) for k in KIND]
        (cache/f"group-{i}.json").write_text(json.dumps(dict(archive=archive, novel=novel), allow_nan=False))
        print(i, process_time()-start, flush=True)
    files.update(Path(m.__file__) for n, m in sys.modules.items()
                 if n.startswith("scripts.continual.") and getattr(m, "__file__", None))
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    desk = residual.source.SOURCE + "optical.csv"
    public = {desk: sha256(subprocess.check_output(["git", "show", desk])).hexdigest()}
    summary = dict(pins=pins, public=public, python=sys.version, numpy=np.__version__, cv2=cv2.__version__,
                   render_cpu=process_time()-start)
    (cache/"generation.json").write_text(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
