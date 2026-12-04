"""Reissue changed successful openings and measure what changed for the following ball."""
from collections import Counter

import numpy as np

from . import tt462_streak_witness as witness
from . import tt471_online_body_examples as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write


def replay(arena,point):
    c=point["card"]
    arena.launch(point["shot"],card=c)
    arena.partner.reset(seed=c["seed"])
    q=[arena.joints[:5].copy()]
    for action in point["actions"]:
        arena.exchange(action,study.M.MP.FAR_COMMAND)
        q.append(arena.joints[:5].copy())
    if (digest_json(arena.events)!=digest_json(point["events"]) or
            digest_json(arena.point_placements())!=digest_json(point["placements"])):
        raise ValueError("Reissued game diverged from its archived physics")
    return np.asarray(q)


def compare_complete_points():
    points={role:[r["point"] for r in _read(study.ROOT/f"{role}.json.gz")["rows"]] for role in study.ROLES}
    points["incumbent"]=[_read(study.bank.ROOT/"candidate"/f"{p['card']['index']:03d}.json.gz")["point"]
                         for p in points["online"]]
    result={}
    for role in ("incumbent","frozen"):
        counts=Counter()
        for original,online in zip(points[role],points["online"],strict=True):
            before,after=original["closing_count"],online["closing_count"]
            counts["longer"]+=int(after>before)
            counts["shorter"]+=int(after<before)
            counts["same_length"]+=int(after==before)
            for i,(v,w) in enumerate(zip(original["placements"]["delivered"],online["placements"]["delivered"])):
                if not study.body.old.same_feed({"placements":{"delivered":[v]}},{"placements":{"delivered":[w]}}):
                    break
                gain=w["near_landed"] and not v["near_landed"]
                loss=v["near_landed"] and not w["near_landed"]
                counts["common_inputs"]+=1
                counts["same_ball_rescued"]+=int(gain)
                counts["same_ball_lost"]+=int(loss)
                if i==0:
                    counts["changed_to_legal_opening"]+=int(gain)
                    counts["lost_legal_opening"]+=int(loss)
        result[role+"_to_online"]=dict(counts)
    _write(study.ROOT/"comparison.json",result)


def run():
    cases=[]
    ready=_read(study.M.T.b.SOURCE)["ready"]
    with witness.court(ready) as (arena,_),study.opponent.enabled([]):
        for row in _read(study.ROOT/"frozen.json.gz")["rows"]:
            p=row["point"]
            i=p["card"]["index"]
            b=_read(study.bank.ROOT/"candidate"/f"{i:03d}.json.gz")["point"]
            if (not any(change[1]==1 for change in row["changes"]) or
                    not p["counted_times"] or not b["counted_times"]):
                continue
            d1,d2=[z["placements"]["delivered"] for z in (p,b)]
            if min(len(d1),len(d2))<2:
                continue
            if d1[0]["target"] != d2[0]["target"] or d1[1]["target"] != d2[1]["target"]:
                raise ValueError("The requested opponent target changed")
            qc,qs=replay(arena,p),replay(arena,b)
            # Same absolute control clock, at/before the earlier next far strike.
            tick=int(min(d1[1]["far_contact"]["time"],d2[1]["far_contact"]["time"])/arena.control_dt)
            n1,n2=[d[1]["near_bounce"] for d in (d1,d2)]
            cases.append(dict(id=p["card"]["id"],old=b["closing_count"],changed=p["closing_count"],
                  clock=tick,max_joint_difference_rad=float(np.max(abs(qc[tick]-qs[tick]))),
                  next_bounce_xyz_delta_m=(np.asarray(n1["ball"])-n2["ball"]).tolist(),
                  next_bounce_velocity_delta_m_s=(np.asarray(n1["velocity"])-n2["velocity"]).tolist(),
                  next_bounce_time_delta_s=n1["time"]-n2["time"],
                  depth_change_cm=100*abs(n1["ball"][1]-n2["ball"][1])))
    _write(study.ROOT/"following-ball.json",dict(cases=cases))


if __name__=="__main__":
    compare_complete_points()
    run()
