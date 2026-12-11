"""Account for all allocated final-parent proposals when native bounce floats differ."""
from unittest.mock import patch

import numpy as np

from . import tt587_motor_discovery as course
from .tt4_transfer_trial import _read, _write, _hash


def finish():
    plan = course.seal()
    arena = course.history.A
    arena.S.C.worker([1])
    i = 5
    case = plan["held"][i]
    base = _read(course.history.dest(case,0))
    cam = _read(course.optical.ROOT/"held-camera.json")
    center = np.asarray(cam["center"])
    precision = np.linalg.inv(cam["covariance"])
    proposals = dict(cold=[dict(law=l,source=None,sample=None) for l in plan["banks"][str(case["id"])]],
                     warm=course.rank_transfer(base["cut"],case,plan))
    with patch.object(arena.S.M.C.core,"draw",arena.DRAW),arena.S.C.NEAR.local.partner.enabled([]):
        snap = arena.snapshot(case)
        for arm,options in proposals.items():
            for j,option in enumerate(options):
                path = course.file("held",i,arm,j)
                if path.exists():
                    continue
                with patch.object(arena.skill,"direct",course.Feedback(option["law"])):
                    trial = arena.branch(case,"paired",None,{"paired":None},snap)
                if trial["cut"]!=base["cut"] or trial["unresolved"]:
                    raise ValueError("Unresolved attempt or different initial observation and history")
                matched = trial["scorable"] and trial["target"]["incoming"]==base["target"]["incoming"]
                diff = {}
                if not matched:
                    leg = case["leg"]
                    changed,original = [b["placements"]["delivered"][leg] for b in (trial,base)]
                    if changed["far_contact"]!=original["far_contact"] or changed["near_bounce"]["step"]!=original["near_bounce"]["step"]:
                        raise ValueError("Different opponent strike or bounce clock")
                    diff = {k:float(np.max(np.abs(np.asarray(changed["near_bounce"][k])-original["near_bounce"][k])))
                            for k in ("ball","velocity","spin")}
                    if not (0<max(diff.values())<1e-9) or not trial["termination"] or trial["target"]["legal"]:
                        raise ValueError("Handle genuinely different cases and unmatched gains separately")
                res = trial["target"]
                _write(path,dict(id=case["id"],sample=j,cue=course.memory.public_state(base["cut"]).tolist(),
                    law=option["law"],source=option["source"],source_sample=option["sample"],legal=res["legal"],
                    answered=res["powered"],following=res["next_legal"] is True,quality=course.public_quality(trial,center,precision),
                    trial=trial,protocol=_hash(course.PLAN),matched=matched,measured_bounce_difference=diff))
                print(case["id"],arm,j,matched,res["legal"],diff,flush=True)


if __name__=="__main__":
    finish()
