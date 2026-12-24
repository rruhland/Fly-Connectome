"""CL806. Paired static Ready images, with no observer or controller changes."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import desk_cameras as optics


ROOT = Path("artifacts/cl806_static_ambiguity")
SEED = 80601
STAMPS = tuple(-1.9 + i * .032 for i in range(5))
# Evaluator only. CL798 signed degrees about the across axis at the Ready origin.
CASES = {"reference": (2., 0.), "tool_only": (-2., 0.), "cameras_only": (2., 4.)}


def rotate_lens(lens, turn):
    """Rotate the camera center and its three row axes about the Ready origin."""
    return replace(lens, eye=turn @ lens.eye, axes=lens.axes @ turn.T)


@dataclass(frozen=True, kw_only=True)
class MovedPair(optics.Rig):
    turn: np.ndarray

    def table(self):
        return rotate_lens(super().table(), self.turn)

    def wrist(self, frame):
        # CL798's mount context removes the tool tilt from the gripper pose.
        return rotate_lens(super().wrist(frame), self.turn)


def render(tool_pitch, camera_pitch):
    """Recreate CL802's empty scene, additionally capturing wrist pixels."""
    from . import flexible_desk, unseen_mount

    rig = MovedPair(turn=unseen_mount.rotation(camera_pitch))
    with unseen_mount.mount(tool_pitch, .76):
        world = flexible_desk.World(rig, SEED, "drop")
        scene = replace(world.sample(-1.), fingers=None, ball=None)
        assert not scene.flex and not np.any(scene.base)
        assert np.allclose(scene.rotation, unseen_mount.rotation(tool_pitch))
        views = {}
        for wrist in (False, True):
            stream = optics.Stream(rig, optics.Sensor(), wrist, SEED + 200000 + int(wrist))
            frames = []
            for stamp in STAMPS:
                frames.append(stream.image(stamp, lambda _: scene))
                stream.index += 1
            views["wrist" if wrist else "side"] = frames
    return views


def compare(frames):
    """Check each decoded BGR image directly. Hashes are only for reproduction."""
    from .desk_marks import black_face
    from .visual_level import ellipse

    rows = []
    for camera in ("side", "wrist"):
        for i, stamp in enumerate(STAMPS):
            images = {k: frames[k][camera][i] for k in CASES}
            expected = (480, 640, 3) if camera == "side" else (640, 480, 3)
            if any(im.shape != expected or im.dtype != np.uint8 for im in images.values()):
                raise ValueError("Unexpected camera output")
            angles = {}
            if camera == "side":
                for key, im in images.items():
                    _, shape = black_face(im)
                    angles[key] = None if shape is None else ellipse(shape)
            pairs = {}
            for key in ("reference", "cameras_only"):
                different = np.any(images[key] != images["tool_only"], axis=2)
                pairs[key] = int(np.count_nonzero(different))
            rows.append(dict(camera=camera, stamp=stamp, side_degrees=angles,
                             sha256={k: sha256(im.tobytes()).hexdigest() for k, im in images.items()},
                             pixels_different_from_tool_only=pairs))
    return rows


def grade(rows):
    """Withhold the bound if the intended pixel witness is absent."""
    passed = all(
        row["pixels_different_from_tool_only"]["cameras_only"] == 0
        and row["pixels_different_from_tool_only"]["reference"] > 0
        and (row["camera"] != "side" or
             all(row["side_degrees"][k] is not None for k in CASES))
        for row in rows
    ) and [(r["camera"], r["stamp"]) for r in rows] == [
        (c, t) for c in ("side", "wrist") for t in STAMPS
    ]
    if not passed:
        return dict(passed=False)
    gap = abs(CASES["tool_only"][0] - CASES["cameras_only"][0])
    return dict(passed=True, equal_prior_minimum_mae_deg=gap / 2,
                equal_prior_maximum_within_one_degree=.5 if gap > 2. else 1.)


def report():
    frames = {k: render(*v) for k, v in CASES.items()}
    rows = compare(frames)
    return dict(seed=SEED, tool_and_camera_degrees=CASES, frames=rows, **grade(rows))


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    result = report()
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Pass", result["passed"], "CPU", process_time() - start)
