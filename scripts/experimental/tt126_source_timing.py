"""Nonqualifying standard-cadence sensing diagnostic on centered low source 9254."""

from collections import deque

import numpy as np

from . import tt127_centered_basin as basin
from . import tt126_far_reversal as detector
from . import tt126_reversal_capture as camera
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt42_learning_course import OPTIC


def inspect(a,res,c,old,anchor,w,cfg):
    cam,rig,*_=res
    moves=w["physical"]["commands"]; basin.tape.setup(a,c,old,anchor)
    eye=basin.mpc.Vision(rig,a.control_dt,raw=True);eye.eye=basin.mpc.LearnedOptics(eye.eye,OPTIC)
    reader=detector.Detector(cfg);circ=deque(maxlen=7); out=[]
    sep=next(e["time"] for e in w["physical"]["events"] if e["kind"]=="separation" and e["collider"]=="rival_racket")
    witness_limits=dict(candidate=w["candidate"],early_needed=[39,40],
         known_first_changed_tick=next(i for i,(x,y) in enumerate(zip(moves,old["actions"])) if x!=y))
    seen_p=[]
    def error(z):
        if z is None:return None
        return dict(p_m=float(np.linalg.norm(z[:3]-a.ball)),v_mps=float(np.linalg.norm(z[3:]-a.velocity)),
                    p_v=np.asarray(z).tolist())
    for i,u in enumerate(moves):
        t=i*detector.DT
        if i<=60:
            fr=cam.capture() if i%2==0 else None
            x=basin.mpc.observed(eye,i,fr,a.joints)
            p=None if fr is None else camera.centers(fr,rig)
            z,yes=reader.update(t,p); ref=None
            if p is not None and t>sep:seen_p.append(p)
            if p is not None:
                if circ and t-circ[-1][0]>2.4/30:circ.clear()
                circ.append((t,p)); ref=detector.candidates(*zip(*circ))[0]
            if 34<=i<=60:
                out.append(dict(tick=i,time=t,raw=p,post_separation_centers=len(seen_p),
                          standard=error(x),segmented=error(z),admitted=bool(yes),
                          truth=np.r_[a.ball,a.velocity].tolist(),
                          blind_split_diagnostic=None if ref is None else {k:v for k,v in ref.items() if k!="z"}))
        _,_,done,cap,_=a.exchange(u,basin.mpc.FAR_COMMAND)
        if done or cap or a.rival_returns>=2:break
    if digest_json(a.events)!=w["event_sha256"]:raise ValueError("9254 physical command receipt changed")
    ready=next((v["tick"] for v in out if v["segmented"] is not None and v["segmented"]["p_m"]<=.025 and
         v["segmented"]["v_mps"]<=.5 and v["truth"][4]<-.9),None)
    q=dict(**witness_limits,true_far_separation_s=sep,first_reliable_segmented_tick=ready,replay_exact=True,frames=out)
    print(w["candidate"],"reliable",ready,[(r["tick"],r["post_separation_centers"],r["admitted"],
           (r["segmented"] or {}).get("v_mps")) for r in out if r["tick"] in (39,40,42,44,46)],flush=True)
    return q


def run():
    # The fully complete new release result is frozen first. Nothing on
    # 9254 contributes to fit, threshold, or prospective roster choice.
    if not detector.REPORT.exists():raise ValueError("Finish the held optical test before source diagnostic")
    c,old,anchor,rows=basin.saved();ready,_=basin.donor.receipt();p=_read(detector.MODEL)
    if c["id"] in p["dev_ids"] or c["id"] in _read(camera.PLAN)["source_ids"]:raise ValueError("Source witness was in TT126")
    result=[]
    with basin.walk.lateral.fixture.school.enabled(),basin.mpc.centered(ready[0.]):
        a=basin.mpc.arena();res=basin.mpc.resources(a)
        try:
            for r in rows:result.append(inspect(a,res,c,old,anchor,r,p["win"]["config"]))
        finally:res[0].close();a.close()
    _write(detector.ROOT/"9254-source-clock.json",dict(id=c["id"],source=_hash(basin.walk.WITNESS),frozen_model=_hash(detector.MODEL),
          before_action=[39,40],diagnostic_only=True,rows=result))


if __name__=="__main__":run()
