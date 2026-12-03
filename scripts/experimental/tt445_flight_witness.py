"""Reissue changed games to locate the first real effect of the optically learned action."""
from multiprocessing import Value

import numpy as np

from . import tt445_optical_footprint as trial
from . import tt440_shared_prefix as exact
from .tt4_transfer_trial import _read, _write


def record(world, card, shot, model):
    a,(cam,rig,stride,lo,hi)=world[:2]
    weights=_read(trial.base.SEED_MAP)["weights"]
    actor=trial.Readout(weights,model)
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    eye=trial.game.MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=trial.game.MP.LearnedOptics(eye.eye,trial.game.G.COURSE.OPTIC)
    ref=actor.home.copy();frames=[];tape=[]
    for tick in range(a.max_steps):
        x,q=exact.observed(a,cam,eye,tick)
        frames.append((tick,None if x is None else x.tolist(),q.tolist(),ref.tolist()))
        u,_,_=actor.command(x,q,ref,stride,lo,hi);tape.append(u.tolist())
        ref=np.clip(ref+u*stride,lo,hi)
        if exact.exchange(a,u):break
    offers=a.point_placements()["delivered"]
    measured=trial.examples(frames,offers,card["id"])
    for r in measured:
        p=next(q for q in offers if q["leg"]==r["leg"])
        r["angle_independent_radius_m"]=float(np.linalg.norm(r["offset"]))
        r["exact_incoming"]=trial.game.C.mixed.h.arrival(a.events,p)
        r["powered"]=bool(r["paid"] and any(q["leg"]==p["leg"]+1 for q in offers))
        if p["near_contact"]:
            event=next((e for e in a.events if e["kind"]=="separation" and e.get("collider")=="learner_racket" and
                        0<=e["time"]-p["near_contact"]["time"]<.12),None)
            r["native_exit_audit_only"]=event["velocity"] if event else None
    return dict(receipt=exact.receipt(a,tape),measured=measured)


def audit(core=3):
    data=_read(trial.ROOT/"observations.json.gz")
    plan=trial.seal()
    model=trial.FootprintModel(data["nominal"],data["changes"])
    games=_read(trial.ROOT/"games.json.gz")
    assert len(games)==len(plan["cards"])
    trial.game.world_init([core],Value("i",0))
    out=[]
    for row,card in zip(games,plan["cards"],strict=True):
        assert row["id"]==card["id"]
        if row["base"]["own"]==row["learned"]["own"] and row["base"]["far"]==row["learned"]["far"]:continue
        rec=dict(id=card["id"])
        for role,m in (("base",None),("learned",model)):
            v=record(trial.game.WORLD,card,plan["shots"][str(card["id"])],m)
            assert row[role]==v["receipt"]
            rec[role]=v["measured"]
        out.append(rec)
        _write(trial.ROOT/"changed-replays.json",out)
    print("Independently reissued both roles on",len(out),"different-score games",flush=True)


if __name__=="__main__":audit()
