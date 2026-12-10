"""Replay the strongest lateral game on the fresh stereo comparison."""
from unittest.mock import patch

from . import tt462_streak_witness as native
from . import tt482_comparison_film as film
from . import tt537_dense_streaks as study
from .tt4_transfer_trial import _hash, _read, _write


def render():
    plan = study.seal()
    result = _read(study.RESULT)
    lateral = [card for card in plan["assessment"] if card["exposure"] == "lateral"]
    scores = result["roles"]["shutter"]["all"]["scores"]
    card = max(lateral, key=lambda item: scores[item["index"]])
    ident = card["id"]
    pair = []
    checks = {}
    ready = _read(study.C.NEAR.source.PLAN)["ready"]
    with (study.C.speed.fast_court(), native.court(ready) as (arena, clearance),
          study.C.NEAR.local.partner.enabled([]), patch.object(study.M.C.core, "draw", study.C.plan.DRAW)):
        for role, label in (("stock", "base"), ("shutter", "trained")):
            path = study.dest(card["index"], role)
            streak = _read(path)
            if not streak["complete"] or len(streak["points"]) != 1:
                raise ValueError("Film needs one complete physical point for each arm")
            point = streak["points"][0]
            replay = native.replay_point(arena, clearance, point, role)
            score = native.validate_record(replay, point, 0)
            if score["closing"] != streak["returns"] or not replay["clearance"]["clear"]:
                raise ValueError("Could not confirm official score or clearance")
            checks[role] = dict(tape_sha256=_hash(path), native=replay)
            pair.append(dict(id=ident, role=label, value=score["closing"],
                             points=[dict(shot=point["shot"], card=point["card"], game=point)]))

    proof = study.ROOT / "lateral-film.json"
    with (study.C.speed.fast_court(), patch.object(film.study.c, "rival", study.C.NEAR.local.partner),
          patch.object(native.motor, "draw", study.C.plan.DRAW)):
        film.render_pairs(pair, [ident], study.ROOT / "lateral-19-native.mp4",
                          ("30 Hz stereo", "Selective extra exposures"), proof, _hash(study.RESULT))
    _write(proof, dict(_read(proof), selection="Longest fresh shutter streak on the lateral assignments",
                       replay=checks, frozen_direct_joint_actor=True))


if __name__ == "__main__":
    render()
