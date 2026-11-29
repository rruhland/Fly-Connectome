"""Test whether the unchanged learned motor field can consume new early estimates."""

from collections import Counter

import numpy as np

from . import tt126_far_reversal as model
from . import tt126_reversal_capture as capture
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def qualify(z,truth):
    return z is not None and truth[4]<-.9 and np.linalg.norm(z[:3]-truth[:3])<=.025 and np.linalg.norm(z[3:]-truth[3:])<=.5


def exact_encoders(source,r,ticks):
    if not ticks:return {}
    i=r["game"]; game=source["rows"][i]; card=source["cards"][i];o={}
    with capture.enabled(),capture.base.centered(source["ready"]):
        a=capture.base.arena(width=64,height=48)
        try:
            a.launch(game["shot"],card=card);a.partner.reset(seed=card["seed"])
            axes=a._arm_ids[1][2]
            for t,u in enumerate(game["actions"][:max(ticks)+1]):
                if t in ticks:o[t]=(a.joints.copy(),a.data.ctrl[axes].copy())
                a.exchange(u,capture.base.FAR_COMMAND)
            wanted=[e for e in game["events"] if e["time"]<=a.data.time+1.e-8]
            if digest_json(wanted)!=digest_json(a.events):raise ValueError("Same actuator evidence did not replay")
        finally:a.close()
    return o


def run():
    d=_read(model.data.OUT);p=_read(model.data.PLAN); cfg=_read(model.MODEL)["win"]["config"];source=_read(model.data.SOURCE)
    bank=capture.base.BANK
    with np.load(bank) as src:field=capture.base.DeepField(src,"local")
    roles=[]; home=np.asarray(p["ready"]); total=Counter()
    for r in d["rows"][len(p["development"]):]:
        detector=model.Detector(cfg)
        far=[e["time"] for e in r["events"] if e["kind"]=="contact" and e["side"]==-1]
        issued_episodes=set(); supported_episodes=set(); in_support=[]
        for f in r["frames"]:
            t=f["t"]*model.DT; z,admit=detector.update(t,f["raw"]); truth=np.asarray(f["truth"])
            if not qualify(z,truth) or qualify(np.asarray(f["standard"]) if f["standard"] is not None else None,truth):
                continue
            j=max((i for i,a in enumerate(far) if 0<=t-a<=.16),default=None)
            if j is None:continue
            in_support.append((f,j,t,z))
        e=exact_encoders(source,r,{f["t"] for f,_,_,_ in in_support if "encoders" not in f})
        for f,j,t,z in in_support:
            q,prior=(np.asarray(f["encoders"]),np.asarray(f["reference"])) if "encoders" in f else e[f["t"]]
            note,conf=field.get(z,q)
            offset=None if note is None else float(np.max(abs((home+conf*(note-home))[:5]-prior[:5])))
            roles.append(dict(id=r["id"],leg=j,from_far_hit_s=t-far[j],public_ball=z.tolist(),
                              encoder=q.tolist(),reference=prior.tolist(),field_confidence=conf,
                              new_requested_motion_rad=offset))
            issued_episodes.add(j)
            if offset is not None and offset>.020:supported_episodes.add(j)
        total["episodes"]+=len(far);total["new_reliable_episodes"]+=len(issued_episodes)
        total["new_reliable_with_motor_support"]+=len(supported_episodes)
    _write(model.ROOT/"motor-support.json",dict(source=_hash(model.data.OUT),detector=_hash(model.MODEL),
        motion=_hash(bank),counts=dict(total),rows=roles,role="Diagnostic uses evaluator truth to count the additional reliable inputs. Stock raw learned field receives only the new optical estimate and actual encoders. Candidate targets were not issued."))
    print("motor support",dict(total),flush=True)


if __name__=="__main__":run()
