"""Reuse actual stereo exposures during the identical physical prefix of paired policy trials."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt562_rehearsal_course as course
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt566_prefix_images")
CAPTURE_LIMIT = 100
FIELDS = ("rgb_sha256", "actions", "public", "events", "placements", "counted_times", "terminal", "reason")


def scene_token(camera):
    # Evaluator guard only. No scene state is sent to the observer or actor.
    arena = camera.wide.arena
    # The native renderer applies these side effects before drawing. Preserve
    # them on cache hits and compare the actual scene that would be rendered.
    arena._color_roles()
    mujoco.mj_kinematics(arena.model, arena.data)
    mujoco.mj_camlight(arena.model, arena.data)
    token = {}
    for owner, names in ((arena.data, ("time", "geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat",
                                       "light_xpos", "light_xdir", "mocap_pos", "mocap_quat")),
                         (arena.model, ("geom_rgba", "mat_rgba", "cam_fovy"))):
        for name in names:
            token[name] = sha256(np.ascontiguousarray(getattr(owner, name)).view(np.uint8)).hexdigest()
    token["regions"] = repr(camera.regions())
    return token


class PointImages:
    """In-process, bounded, same worker and same physical point only."""
    def __init__(self, card, shot, ordinal, opening):
        self.identity = digest_json([card, shot, ordinal, opening])
        self.frames = []
        self.actions = []
        self.wide = None

    @contextmanager
    def trial(self, card, shot, ordinal, opening, *, record):
        if digest_json([card, shot, ordinal, opening]) != self.identity:
            raise ValueError("Cannot reuse pixels across different points")
        if record and (self.frames or self.actions):
            raise ValueError("Reference is already populated")
        stats = dict(captures=0, reused=0, live=0, first_different_action=None, scene_fallback=False)
        active = True
        tick = 0
        capture = course.optics.ROI.Camera.capture
        command = course.actor.Actor.command

        def image(camera):
            nonlocal active
            i = stats["captures"]
            stats["captures"] += 1
            if self.wide is None:
                self.wide = camera.wide
            if camera.wide is not self.wide:
                raise ValueError("A new worker or camera requires a new prefix")
            if record and i < CAPTURE_LIMIT:
                token = scene_token(camera)
                frame = capture(camera)
                stored = {eye: np.copy(pixels) for eye, pixels in frame.items()}
                for pixels in stored.values():
                    pixels.setflags(write=False)
                self.frames.append((token, stored))
            elif active and not record and i < len(self.frames):
                token, stored = self.frames[i]
                current = scene_token(camera)
                if token == current:
                    stats["reused"] += 1
                    return stored
                stats["differing_fields"] = [k for k in token if token[k] != current[k]]
                stats["scene_fallback"] = True
                active = False
                frame = capture(camera)
            else:
                frame = capture(camera)
            stats["live"] += 1
            return frame

        def issue(actor, *args):
            nonlocal tick, active
            actual = command(actor, *args)
            if record and tick < 2 * CAPTURE_LIMIT:
                self.actions.append(actual.copy())
            elif not record and active:
                if tick >= len(self.actions):
                    active = False
                elif not np.array_equal(actual, self.actions[tick]):
                    active = False
                    stats["first_different_action"] = tick
            tick += 1
            return actual

        with patch.object(course.optics.ROI.Camera, "capture", image), patch.object(course.actor.Actor, "command", issue):
            yield stats


def run(core):
    p = course.check()
    course.S.C.worker([core])
    ROOT.mkdir(exist_ok=True)
    rows = []
    # Different shots, a full zero, and a second ordinary serve after a real no-feed.
    for index, ordinal, role, cache_first in ((1,0,"1+",False), (2,0,"1+",True),
                                              (3,0,"1+",True), (7,1,"1+",False)):
        case = course.stages(p,"search")[index]
        deck, i = course.recipe(p,"search",case)
        def original(who):
            return _read(course.destination("search",case,who))["points"][ordinal]
        source = original(course.ZERO)
        child = original(role)
        card, shot = course.S.match.serve(deck,i,ordinal)
        opening = source["opening_count"]
        data = PointImages(card,shot,ordinal,opening)
        def play(who):
            observers = []
            initialize = course.optics.StockObserver.__init__
            def track(instance, *args):
                initialize(instance, *args)
                observers.append(instance)
            with patch.object(course.optics.StockObserver, "__init__", track):
                outcome = course.point(p,card,shot,who,ordinal,opening,True,record=True)
            observer, = observers
            outcome["rgb_sha256"] = observer.K.hexdigest()
            return outcome
        ordinary_base = play(course.ZERO)
        with data.trial(card,shot,ordinal,opening,record=True):
            base = play(course.ZERO)
        outcomes = {}
        for mode in (("reused","ordinary") if cache_first else ("ordinary","reused")):
            if mode == "reused":
                with data.trial(card,shot,ordinal,opening,record=False) as use:
                    outcomes[mode] = play(role)
            else:
                outcomes[mode] = play(role)
        checks = {k: digest_json(outcomes["ordinary"][k]) == digest_json(outcomes["reused"][k]) for k in FIELDS}
        if any(digest_json(base[k]) != digest_json(ordinary_base[k]) for k in FIELDS):
            raise AssertionError("Cache recording changed reference")
        for k in set(FIELDS) - {"public", "rgb_sha256"}:
            if (digest_json(base[k]) != digest_json(source[k]) or
                digest_json(outcomes["ordinary"][k]) != digest_json(child[k])):
                raise AssertionError(f"Original signed/native tape changed on {case} {k}")
        if not all(checks.values()) or not use["reused"] or use["scene_fallback"]:
            raise AssertionError((case, checks, use))
        row = dict(start=case["id"], point_id=card["id"], width=case["width"], point_index=ordinal,
                   role=role, opening=opening, reason=child["reason"], closing=child["closing_count"],
                   controls=len(child["actions"]), checks=checks, image_cache=use,
                   bytes=sum(sum(a.nbytes for a in rgb.values()) for _,rgb in data.frames),
                   base_cpu_s={"ordinary":ordinary_base["point_cpu_s"], "record":base["point_cpu_s"]},
                   rgb_sha256=outcomes["ordinary"]["rgb_sha256"],
                   cpu_s={k:z["point_cpu_s"] for k,z in outcomes.items()})
        rows.append(row)
        print(row,flush=True)
    _write(ROOT/"native-checks.json", dict(protocol_sha256=_hash(course.PLAN), rows=rows))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--core",type=int,default=2)
    run(parser.parse_args().core)
