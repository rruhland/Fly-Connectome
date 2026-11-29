"""Capture causal standard stereo points across native far-racket discontinuities."""

import argparse
from pathlib import Path

import numpy as np

from . import tt38_joint_mpc as base
from .tt29_fast_camera import native_ball_pixels
from .tt35_error import triangulate
from .tt42_learning_course import OPTIC
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt54_training_speedups import enabled


ROOT=Path("artifacts/tt126_far_reversal")
SOURCE=Path("artifacts/tt107_continued_interception/live.json.gz")
PLAN=ROOT/"protocol.json"
OUT=ROOT/"clock.json.gz"
DT=base.DT


def freeze():
    source=_read(SOURCE)
    ids=[c["id"] for c in source["cards"][:24]]
    assert len(ids)==len(set(ids))
    r=np.random.default_rng(126511).permutation(24).tolist()
    d=dict(source=_hash(SOURCE),optics=_hash(OPTIC),ready=source["ready"],development=r[:7],held=r[7:],
           max_far_per_point=4,frame_period_s=2*DT,confidence_error_budget_m=.025,error_budget_mps=.5,
           window_after_hit_s=.20,source_ids=ids,policy="Original synchronized exterior stereo at 30 Hz and motor/control clock at 60 Hz, natural continuous physical points. Exact replay only; no new actor outcome selects a release. Fitting is on whole release IDs from the first 7 in the fixed shuffle. Detector sees only the ordinary stereo center history. Physical touch and velocities are evaluator labels, not detector time anchors.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists():
        if _read(PLAN)!=d:raise ValueError("Changed locked release boundary")
    else:_write(PLAN,d)
    print("dev ids",[ids[j] for j in r[:7]],"held ids",[ids[j] for j in r[7:]],flush=True)


def centers(frames,rig):
    q=[native_ball_pixels(frames[n]) for n in ("left","right")]
    if any(b is None or b.clipped for b in q):return None
    p=triangulate([b.center for b in q],rig)
    return None if p is None or not np.isfinite(p).all() else p.tolist()


def sample(a,resources,doc,i,limit):
    c=doc["cards"][i]; r=doc["rows"][i]; camera,rig,*_=resources
    a.launch(r["shot"],card=c);a.partner.reset(seed=c["seed"])
    eye=base.Vision(rig,a.control_dt,raw=True);eye.eye=base.LearnedOptics(eye.eye,OPTIC)
    events=[e for e in r["events"] if e["kind"]=="contact" and e["side"]==-1][:limit]
    last=min(len(r["actions"]),int(np.ceil((events[-1]["time"]+.36)/DT)) if events else len(r["actions"]))
    packet=[]
    for t,u in enumerate(r["actions"][:last]):
        frames=camera.capture() if t%2==0 else None
        q=a.joints; x=base.observed(eye,t,frames,q); f=eye.eye.latest
        packet.append(dict(t=t,exposure=frames is not None,
              raw=None if frames is None else centers(frames,rig),standard=None if x is None else x.tolist(),
              standard_clock=None if f is None else float(f.time),
              encoders=q.tolist(),reference=a.data.ctrl[a._arm_ids[1][2]].tolist(),issued=u,
              truth=np.r_[a.ball,a.velocity].tolist()))
        a.exchange(u,base.FAR_COMMAND)
    expected=[e for e in r["events"] if e["time"]<=a.data.time+1e-8]
    if digest_json(a.events)!=digest_json(expected):raise ValueError(f"Native camera replay changed on {c['id']}")
    return dict(id=c["id"],game=i,events=expected,frames=packet,exact=True)


def run():
    p=_read(PLAN); doc=_read(SOURCE)
    if p["source"]!=_hash(SOURCE) or p["optics"]!=_hash(OPTIC):raise ValueError("Changed native capture sources")
    d=dict(protocol=_hash(PLAN),rows=[],complete=False)
    if OUT.exists():
        d=_read(OUT)
        if d["protocol"]!=_hash(PLAN):raise ValueError("Changed public clock acquisition")
    with enabled(),base.centered(p["ready"]):
        a=base.arena();res=base.resources(a)
        try:
            for i in (p["development"]+p["held"])[len(d["rows"]):]:
                row=sample(a,res,doc,i,p["max_far_per_point"]);d["rows"].append(row)
                d["complete"]=len(d["rows"])==24;_write(OUT,d)
                print("new far clock",row["id"],len(row["frames"]),sum(bool(f["raw"]) for f in row["frames"]),flush=True)
        finally:res[0].close();a.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("plan","run"))
    d=p.parse_args();freeze() if d.phase=="plan" else run()
