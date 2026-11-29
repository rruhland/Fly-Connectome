"""Test actual event-driven RGB collection on separate sealed receiving prefixes."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt139_public_duty as law
from . import tt139_exact_screen as foundation
from .tt75_forward_install import Session
from .tt4_transfer_trial import _hash,_read,_write

ROOT, mpc, school=foundation.ROOT, foundation.mpc, foundation.school
FROM=Path("artifacts/tt91_retina_budget/protocol.json")
PLAN,OUT=ROOT/"public-duty-held.protocol.json",ROOT/"public-duty-held.json"
IDS=(7398,13344,14429,10762)
LIMIT_P,LIMIT_V,LIMIT_W=.001,.025,6.


class Attention(Session):
    """Observe no images when the old real RGB tracker is confidently outgoing."""
    def begin(self):
        self.paused=False;self.omitted=0
        super().begin()

    def public(self,x):
        self.paused=bool(law.rest(x))

    def capture(self,now):
        if self.paused:
            self.next_image+=self.retina.period
            self.omitted+=1
            # Advance the ordinary periodic clock on known outgoing slots.
            # Miss-triggered reacquisition is unknowable on skipped images;
            # this is a deliberate approximation, evaluated on real crops.
            if not self.retina.force_wide and now-self.retina.last_wide>=1/30-1e-7:
                self.retina.last_wide=now
            return
        super().capture(now)


def seal():
    p=_read(FROM);cases=[]
    prof=_read(law.OUT)
    if prof["pooled"]["fallback_changed_at_search"] or prof["pooled"].get("nonidentical_dense_at_search"):
        raise ValueError("The optimistic archive screen did not preserve all sampled native searches")
    for r in p["rows"]:
        if r["id"] in IDS:cases.append(dict(r,cap=r["tick"]+23))
    paths={FROM,law.OUT,foundation.SETTINGS}|{Path(c["source"]) for c in cases}
    z=dict(settings=p["settings"],cases=cases,files={str(f):_hash(f) for f in sorted(paths)},
         direction=dict(y_stop=law.STOP_Y,min_vy=law.MIN_OUTBOUND),
         gate=dict(position_m=LIMIT_P,velocity_mps=LIMIT_V,spin_radps=LIMIT_W,support_changes=0),
         criteria="Separate archived physical prefixes, replayed once with their observed standard RGB and encoders. The public outbound point gate sees the last ordinary 30-Hz observation only. Both paths use actual cropped optics. Freeze the shape and limits before real comparison. Any missing supported dense call or larger discrepancy at a stock search vetoes this candidate for general deployment. Standard independent matched gameplay still required if this diagnostic passes.")
    if PLAN.exists() and _read(PLAN)!=z:raise ValueError("Changed independent held windows")
    _write(PLAN,z)


def valid(fit,now):
    if fit is None:return None
    (pv,w),est=fit
    return ((pv,w),est) if (-.85>pv[4] and 0<=now-est.time<=.245 and np.isfinite(pv).all() and np.isfinite(w).all()) else None


class Pair:
    def __init__(self,arena,rig,wide,settings):
        self.arena=arena
        self.ref=Session(arena,rig,wide,settings)
        # Reuse ordinary callback only once when paired counterfactual sensors
        # see the exact same native timestamp. No camera placement is shared.
        arena._contacts=self.ref.original
        self.active=Attention(arena,rig,wide,settings)
        self.original=self.ref.original
        arena._contacts=self.contacts
        self.times=[]

    def begin(self):self.ref.begin();self.active.begin()

    def contacts(self,incoming):
        self.original(incoming)
        t=float(self.arena.data.time)
        if t<self.ref.next_image-1e-8 or self.arena.terminated or self.arena.truncated:return
        pairs=(self.ref,self.active) if len(self.times)%2==0 else (self.active,self.ref)
        for s in pairs:s.capture(t)
        self.times.append(t)

    def close(self):
        self.active.close();self.ref.close();self.arena._contacts=self.original


def run():
    spec=_read(PLAN)
    if any(_hash(Path(p))!=h for p,h in spec["files"].items()):raise ValueError("Sealed sensor-decision case changed")
    result=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if result["protocol"]!=_hash(PLAN):raise ValueError("Wrong fixed physical sensor receipt")
    docs={}
    with school.enabled():
        for item in spec["cases"][len(result["rows"]):]:
            src=item["source"]
            if src not in docs:docs[src]=_read(Path(src))
            d=docs[src];i=item["i"];c,tape=d["cards"][i],d["rows"][i]
            if c["id"]!=item["id"]:raise ValueError("Wrong physical release")
            t0=process_time()
            with mpc.centered(d["ready"]):
                a=mpc.arena();wide,rig,*_=mpc.resources(a)
                pair=Pair(a,rig,wide,spec["settings"])
                eye=mpc.Vision(rig,a.control_dt,raw=True)
                eye.eye=mpc.LearnedOptics(eye.eye,school.course.OPTIC)
                search={n["tick"] for n in tape["searches"]}
                comparison=Counter();search_claims=[];wide_cpu=0.
                try:
                    a.launch(tape["shot"],card=c);a.partner.reset(seed=c["seed"])
                    pair.begin()
                    for j,u in enumerate(tape["actions"][:item["cap"]]):
                        t=process_time();image=wide.capture() if j%2==0 else None;wide_cpu+=process_time()-t
                        x=mpc.observed(eye,j,image,a.joints)
                        pair.active.public(x)
                        now=j*a.control_dt
                        ref,act=(valid(s.fit(now),now) for s in (pair.ref,pair.active))
                        comparison["controls"]+=1
                        comparison["support_changes_all"]+=bool((ref is None)!=(act is None))
                        if j in search:
                            comparison["searches"]+=1
                            b=bool((ref is None)!=(act is None))
                            comparison["support_changes"]+=b
                            measure=dict(tick=j,reference_dense=ref is not None,event_driven_dense=act is not None)
                            if ref and act:
                                pv,w=ref[0]; r,s=act[0]
                                pos=float(np.max(np.abs((r-pv)[:3])));vel=float(np.max(np.abs((r-pv)[3:])))
                                spin=float(np.max(np.abs(s-w)))
                                phase=bool(ref[1].bounce==act[1].bounce)
                                measure.update(pos_m=pos,vel_mps=vel,spin_radps=spin,identical_stamp=phase)
                                comparison["changed_dense"]+=not (pos==vel==spin==0 and phase)
                                comparison["out_of_band"]+=pos>LIMIT_P or vel>LIMIT_V or spin>LIMIT_W or not phase
                            search_claims.append(measure)
                        a.exchange(np.asarray(u),mpc.FAR_COMMAND)
                    r=pair.ref.stats();b=pair.active.stats()
                    result["rows"].append(dict(id=c["id"],counts=dict(comparison),searches=search_claims,
                        reference=r,event_driven=b,omitted=pair.active.omitted,
                        standard_wide_cpu_s=wide_cpu,wall_counterpart_cpu_s=process_time()-t0))
                    _write(OUT,result)
                    print(c["id"],dict(comparison),"skipped",pair.active.omitted,"sensor CPU",
                          round(r["camera_cpu_seconds"],3),round(b["camera_cpu_seconds"],3),flush=True)
                finally:
                    pair.close();wide.renderer._gl_context.make_current();wide.close();a.close()
    result["complete"]=True
    result["screen_pass"]=not any(r["counts"].get("support_changes") or r["counts"].get("out_of_band") for r in result["rows"])
    _write(OUT,result)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run"))
    globals()[q.parse_args().mode]()
