"""Replay three observed low contacts and swap only their measured world angular velocities."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt297_frozen_reproduction as study
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_ready import centered
from .tt4_arena import mujoco
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt303_impact_spin")
CASES = (15017, 9386, 11071)


def play(arena, card, row, *, peer=None):
    opening = row["placements"]["delivered"][0]
    contact = opening["near_contact"]
    if not contact:
        raise ValueError("Cannot vary spin at a missing contact")
    dt = arena.model.opt.timestep
    target = contact["time"] - dt
    arena.launch(row["shot"], card=card)
    arena.partner.reset(seed=card["seed"])
    aero = arena._aerodynamics
    cue = {}

    def intervention():
        if abs(arena.data.time - target) < 1e-8:
            state = np.r_[arena.data.qpos, arena.data.qvel, arena.data.ctrl, arena.data.time]
            cue.update(pre_sha256=sha256(state.tobytes()).hexdigest(),
                       pre_events=digest_json(arena.events), original_world=arena.spin.tolist())
            if peer is not None:
                quat = arena.data.qpos[arena._ball_joint+3:arena._ball_joint+7]
                inv = quat * np.array([1., -1., -1., -1.])
                local = np.empty(3)
                mujoco.mju_rotVecQuat(local, np.asarray(peer), inv)
                arena.data.qvel[arena._ball_dof+3:arena._ball_dof+6] = local
                np.testing.assert_allclose(arena.spin, peer, atol=1e-10, rtol=0)
        aero()

    passive = 0
    with patch.object(arena, "_aerodynamics", intervention):
        for tick in range(len(row["actions"]) + 90):
            if arena.terminated or arena.truncated:
                break
            if peer is None and tick == len(row["actions"]):
                break
            if peer is not None and any(e["time"] >= contact["time"] and
                                        (e["kind"] == "point" or (e["kind"] == "legal_return" and e["side"] == 1))
                                        for e in arena.events):
                break
            if tick < len(row["actions"]):
                u = row["actions"][tick]
            else:
                u = np.zeros(arena.action_size)
                passive += 1
            arena.exchange(u, np.zeros(5))
    if not cue:
        raise ValueError("Intervention never reached the last precontact step")
    if peer is None and (digest_json(arena.events) != digest_json(row["events"]) or
                         digest_json(arena.point_placements()) != digest_json(row["placements"]) or
                         digest_json(audit(arena.events, opening_side=1)) != digest_json(row["score"])):
        raise ValueError("Unaltered full action replay diverged")
    following = [e for e in arena.events if e["time"] >= target + dt/2]
    hit = next(e for e in following if e["kind"] == "contact" and e["side"] == 1)
    if abs(hit["time"] - contact["time"]) > dt/2:
        raise ValueError("Altered spin changed the first collision step")
    separation = next((e for e in following if e.get("collider") == "learner_racket" and e["kind"] == "separation"), None)
    settle = next(e for e in following if e["kind"] == "point" or (e["kind"] == "legal_return" and e["side"] == 1))
    return dict(**cue, imposed_world=peer, contact=hit, separation=separation, settlement=settle,
                paid=settle["kind"] == "legal_return", appended_hold_controls=passive)


def run():
    source = study.tape("coverage")
    doc = study.validate("coverage")
    cases = {c["id"]: (c,r) for c,r in zip(doc["cards"], doc["rows"], strict=True) if c["id"] in CASES}
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = dict(cases=CASES, source_sha256=_hash(source), factor="All nine crossings of actual precontact world "
                "spin with exact recipient state one native substep before its first contact. Baselines run "
                "complete. Modified tapes stop at near legal payment or point end. Last reference may be held "
                "if a perturbed flight takes longer than the original taped point. Evaluator diagnosis only.")
    plan_file = ROOT/"protocol.json"
    if plan_file.exists() and digest_json(_read(plan_file)) != digest_json(plan):
        raise ValueError("Existing assignment changed")
    _write(plan_file, plan)
    with centered(doc["ready"]), closing(study.normal.opponent.arena()) as arena:
        original = {i: play(arena, *cases[i]) for i in CASES}
        tests = []
        for i in CASES:
            for donor in CASES:
                v = original[i] if donor == i else play(arena, *cases[i], peer=original[donor]["original_world"])
                if any(v[k] != original[i][k] for k in ("pre_sha256", "pre_events", "original_world")):
                    raise ValueError("Intervention prefix differed")
                tests.append(dict(recipient=i, donor=donor, **v))
    _write(ROOT/"outcomes.json", dict(plan_sha256=_hash(plan_file), rows=tests))


if __name__ == "__main__":
    run()
