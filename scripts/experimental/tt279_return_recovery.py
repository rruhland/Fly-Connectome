"""Read stock optical and encoder recovery on two pairs of paid tape alternatives."""
from contextlib import closing

import numpy as np

from . import tt279_sparse_credit as sparse, tt279_wing_diagnosis as normal
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from .tt33_joint import FAR_COMMAND, resources
from .tt4_transfer_trial import _hash, _write


BASE = sparse.base
OUT = BASE.ROOT / "return-recovery.json"
ROLES = ("dose-12", "issued-only")


def collect(a, renderer, rig, ready, card, row):
    a.launch(row["shot"], card=card)
    a.partner.reset(seed=card["seed"])
    eye = BASE.MP.Vision(rig, a.control_dt, raw=True)
    eye.eye = BASE.MP.LearnedOptics(eye.eye, BASE.EVAL.course.OPTIC)
    tape = []
    for tick, u in enumerate(row["actions"]):
        q = a.joints
        x = BASE.MP.observed(eye, tick, renderer.capture() if tick % 2 == 0 else None, q)
        tape.append(dict(tick=tick, q=q.tolist(), x=x.tolist() if x is not None else None))
        a.exchange(u, FAR_COMMAND)
    if (digest_json(a.events) != row["tt243"]["event_sha256"]
            or digest_json(a.point_placements()) != digest_json(row["placements"])):
        raise ValueError("Observed recovery did not exactly replay the physical point")
    hit, reply = row["placements"]["delivered"]
    res = normal.response(row, hit)
    leave, land = res["separated"], res["legal"]
    if not leave or not land or not reply["far_contact"]:
        raise ValueError("The compared alternatives must both physically return and elicit a response")
    t = leave["time"]
    dt = a.control_dt
    end = reply["far_contact"]["time"]
    centered_home = np.asarray(ready)[:5]
    pre_far = [f for f in tape if t <= f["tick"]*dt < end]
    for f in pre_far:
        q, prev = np.asarray(f["q"])[:5], np.asarray(tape[f["tick"]-1]["q"])[:5]
        f["ready_linf_rad"] = float(np.max(abs(q-centered_home)))
        f["speed_linf_rad_s"] = float(np.max(abs(q-prev))/dt)
        f["ready_floor_s"] = f["ready_linf_rad"]/4.16
    label = [f["ready_linf_rad"] <= .10 and f["speed_linf_rad_s"] <= .35 for f in pre_far]
    stable = next((f for i,f in enumerate(pre_far) if len(label[i:i+5])==5 and all(label[i:i+5])),None)
    at_fixed = next((f for f in pre_far if f["tick"]*dt - t >= .20), None)
    outgoing = next((f for f in pre_far if t+.08 <= f["tick"]*dt < t+.32
                     and f["x"] is not None and f["x"][4] > .9), None)
    return dict(id=card["id"], incoming=BASE.incoming(row), actuated_legal=row["score"]["learner"],
                settled_velocity_mps=leave["velocity"], settled_spin=leave["spin"], far_landing=land["location"],
                encoder_200ms=at_fixed, first_optical_departure=outgoing,
                stable_ready_start_from_separation_s=stable["tick"]*dt-t if stable else None,
                far_answer_from_separation_s=end-t, answer_sector=reply["selected_sector"],
                far_answer_bounce=reply["near_bounce"]["location"], before_far_encoder_and_rgb_estimate=pre_far)


def report():
    p = sparse.checked()
    docs = {k: sparse.receipt(k, p) for k in ROLES}
    cards = p["assessment"]
    ready = docs[ROLES[0]]["ready"]
    if any(d["ready"] != ready for d in docs.values()):
        raise ValueError("Initial body differs")
    values = {k: [] for k in ROLES}
    with centered(ready), closing(BASE.lesson.FAR.arena(protocol="random")) as a:
        renderer, rig, *_ = resources(a)
        with closing(renderer):
            for k,d in docs.items():
                for c,r in zip(cards,d["rows"],strict=True):
                    values[k].append(collect(a,renderer,rig,ready,c,r))
    _write(OUT, dict(protocol=_hash(sparse.PLAN),
                     sources={k:_hash(BASE.ROOT / f"{k}.json.gz") for k in ROLES}, records=values,
                     definition="Read own encoders and stock optical estimate without actor or updates. Stably ready "
                                "is five consecutive 60 Hz encoder frames within .10 rad (all five blade joints) "
                                "and speed at most .35 rad/s; readiness speed floor uses 4.16 rad/s command bound "
                                "as a nominal indicator, not a learned time prediction. Fields measuring the actual "
                                "far answer are evaluator-only, never available in advance. Equal legal outcomes are "
                                "postselected. No score after the powerfully answered ball is known; cap-three tapes."))
    for k, rows in values.items():
        print(k, [(r["id"], r["stable_ready_start_from_separation_s"], r["far_answer_from_separation_s"],
                   r["encoder_200ms"]["ready_linf_rad"], r["first_optical_departure"] is not None) for r in rows],flush=True)


if __name__ == "__main__":
    report()
