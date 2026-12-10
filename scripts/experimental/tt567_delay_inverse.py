"""One bounded local actuator response lead, without a new racket or strike target."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time
import numpy as np

from . import tt545_blade_skill as fit, tt516_tilt_trials as T
from . import tt547_signed_innovation as rails
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path("artifacts/tt567_delay_inverse")
PLAN=ROOT/"preflight-protocol.json";RESULT=ROOT/"public-actuation-preflight.json"
INPUT=Path("artifacts/tt521_shadow_reference/natural-transfer")
LEAD=.60
EFFORT=.24
DAMP=.11
SEED=5671205


@lru_cache(maxsize=1)
def weight():
    return np.asarray(_read(fit.PLANT)["weights"])


def forecast(q,previous,ref,u,W):
    return np.r_[fit.features(q,previous,ref),u[:5]]@W


def clip(u,ref,stride,lo,hi):
    return rails.limit_signed(u,ref,stride,lo,hi)


def lead(q,prev,ref,u,stride,lo,hi,W,factor=1.):
    q1=q.copy();v1=forecast(q,prev,ref,u,W);q1[:5]+=v1
    r1=np.clip(ref+stride*u,lo,hi)
    keep=clip(u,r1,stride,lo,hi)
    v2=forecast(q1,q,r1,keep,W)
    demand=LEAD*float(factor)*(v2-v1)
    response=W[-5:].T
    A=response/.012
    desired=np.linalg.solve(A.T@A+DAMP*np.eye(5),A.T@(demand/.012))
    wanted=desired*min(1.,EFFORT/max(.001,np.linalg.norm(desired)))
    issued=u.copy()
    issued[:5]=clip(u[:5]+wanted,ref[:5],stride[:5],lo[:5],hi[:5])
    actual=issued[:5]-u[:5];achieved=response@actual
    aligned=float(achieved@demand/max(1.e-10,demand@demand))
    return issued,dict(v1=v1.tolist(),v2=v2.tolist(),requested_delta=desired.tolist(),inv_wanted=wanted.tolist(),
                       actual_delta=actual.tolist(),requested_advance=demand.tolist(),
                       modeled_advance=achieved.tolist(),fraction_lead_achievable=aligned,
                       ordinary_saturated=int(np.sum(abs(u[:5])>=.79999)))


def admissible(x,q,prev,mapper):
    if x is None or x[4]>-1.10 or not -1.64<x[1]<-.68:return None
    a,b=mapper.predict(np.stack((q,prev)))
    gap=x[1]-a[1]
    closing=float((a[1]-b[1])*60.-x[4])
    if closing<1.0 or not .07<gap<.95:return None
    t=(gap-.035)/closing
    def smooth(s):
        z=float(np.clip(s,0.,1.));return z*z*(3.-2.*z)
    h=smooth((.215-t)/.055)*smooth((t-.043)/.040)
    if h<.02:return None
    return h,t


class Servo:
    def __init__(self,base,prev):
        self.base=base;self.past=np.array(prev).copy()
        self.amount=0.;self.enabled=False;self.moves=[]
        self.W=weight();self.mapper=T.C.mapper()

    def configure(self,family,amount):
        if family!="tilt":raise ValueError("Unexpected paired-harness invocation")
        self.amount=float(amount);self.enabled=bool(amount)

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        old=self.past;self.past=q.copy()
        if not self.enabled:return u
        if x is not None and x[4]>.7:self.enabled=False;return u
        check=admissible(x,q,old,self.mapper)
        if check is None:return u
        factor,tau=check
        proposed,note=lead(q,old,ref,u,stride,lo,hi,self.W,factor)
        self.moves.append(dict(t=self.base.calls-1,actual_optical_gate_s=tau,factor=factor,nominal_u=u.tolist(),
                               actually_issued_delta=(proposed-u).tolist(),**note))
        return proposed


def seal():
    if PLAN.exists():
        r=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in r['pins'].items()):raise ValueError("Changed predeclared real actuator test")
        return r
    sources=sorted(INPUT.glob("branch-*-stock.json.gz"));held=sorted(fit.ROOT.glob("held-body-*.json.gz"))
    pins={str(f):_hash(f)for f in (Path(__file__),fit.PLANT,fit.PLAN,rails.CALIBRATION,T.C.plan.PLAN,T.RULE,
          T.tilt.body.actuator.board.MAP,*held,*sources)}
    d=dict(schema="tt567-fixed-model-current-intent-delay-compensation",seed=SEED,pins=pins,
        archives=[str(f)for f in sources],held_actual_control_probes=[str(f)for f in held],
        mechanism="Existing absolute linear plant learned from real issued and measured TT545 body states, no new fit from this screen. Estimate one actual next encoder increment under the incumbent command, then one more under holding that same currently feasible command. A bounded damped inverse targets .60 of that predicted change one clock earlier. Do not supply a blade goal, chosen outgoing lane, attack/boost sign, future command or body sequence. Current public relative-motion cue activates only late inbound. Recompute from actual q and actual own servo reference every tick. Same original direct policy, joint bounds and physical TT478 oppose.",
        viability="Fixed learned first-order response on independent physically perturbed held roots must show differential RMS < 90% of predicting zero and correct sign on >=60% of truly material actuation effects. Existing TT521 unchanged public near contacts must offer >=4 enrolled physically experienced arrivals with at least 3 nontrivial attainable adjustments (.025 normalized) before actual target impact, including at least two actual short/long failures and two originally paid. Pre-contact impact time is outside control and used only to stop the retrospective screen. Do not try a larger dose when weak.",
        experiment="If screen clears, exact public prefix of up to eight feasible measured TT503 receipts, predetermined balanced short, long and paid strata, with physical unchanged zero and one sole lead policy. Hold the actual far reply exact. Final choice requires >1 genuinely answered prior fault repaired, no loss on earlier paid controls, and sign-correct measured early velocity authority, including one actual follow-up. No new stroke, hidden posture/timing, or ordinary games without real paid evidence.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,d);return d


def held_effect(p,W):
    rows=[]
    for fn in p["held_actual_control_probes"]:
        b=_read(Path(fn));orig=b["baseline"][0]
        for r in b["courses"]:
            z=r["rows"][0]
            if any(orig[k]!=z[k]for k in ("q","prev","ref")):raise ValueError("Held probe did not begin at matched body state")
            u=np.asarray(z["u"])[:5]-orig["u"][:5]
            actual=np.asarray(z["q_next"])[:5]-orig["q_next"][:5]
            if np.max(abs(u))<.015:continue
            y=u@W[-5:]
            rows.append(dict(id=b['case']['id'],actual=actual.tolist(),estimated=y.tolist(),effect=u.tolist()))
    A=np.asarray([r["actual"]for r in rows]);B=np.asarray([r["estimated"]for r in rows])
    strong=abs(A)>=.0015
    return dict(rows=rows,pairs=len(A),n_releases=len({r['id']for r in rows}),
        rms=float(np.mean((A-B)**2)**.5),zero_rms=float(np.mean(A*A)**.5),
        signed=int(np.sum(np.sign(A[strong])==np.sign(B[strong]))),material=int(np.sum(strong)))


def headroom(p,W):
    out=[]
    stride,lo,hi=map(np.asarray,_read(rails.CALIBRATION)["rows"][0]["record"]["calibration"])
    mapper=T.C.mapper()
    for fn in p["archives"]:
        doc=_read(Path(fn));c=doc["case"];b=doc["branch"];h=b["target_contact"]
        if not h or not b["target"]:continue
        rows=b["public"];history=[]
        for v,w in zip(rows[:-1],rows[1:]):
            if w["t"]>=h["step"]:break
            q,prev,ref,u=(np.asarray(y)for y in (w['q'],v['q'],w['ref'],w['u']))
            k=admissible(w["x"],q,prev,mapper)
            if k is None:continue
            proposed,z=lead(q,prev,ref,u,stride,lo,hi,W,k[0])
            z.update(t=w["t"],estimated_to_impact=k[1],ordinary_tracking_error=float(np.max(abs(ref[:5]-q[:5]))),
                     legit_command_delta=float(np.max(abs(proposed-u))))
            history.append(z)
        material=[z for z in history if z["legit_command_delta"]>.025 and z["fraction_lead_achievable"]>.20]
        out.append(dict(id=c["id"],key=c["key"],leg=c["leg"],paid=bool(b["target"]["legal"]),
            kind=c["kind"],width=c["scope"],source=fn,N=len(history),material=len(material),eligible=len(material)>=3,
            median_headroom=float(np.median([z["fraction_lead_achievable"]for z in history])) if history else None,history=history))
    return out


def preflight():
    p=seal();W=weight()
    H=held_effect(p,W);A=headroom(p,W)
    g=dict(measured_signed_authority=bool(H["n_releases"]>=3 and H["material"]>=12 and H["rms"]<.90*H["zero_rms"] and
                    H["signed"]>=.60*H["material"]),
           admitted_archive_deficits=sum(r["eligible"]and not r["paid"]for r in A)>=2,
           admitted_archive_paid=sum(r["eligible"]and r["paid"]for r in A)>=2)
    result=dict(protocol_sha256=_hash(PLAN),actuation=H,archive=A,gate=g,advance=all(g.values()))
    _write(RESULT,result)
    print("TT567",g,{k:v for k,v in H.items()if k!='rows'},
          [(r['id'],r['leg'],r['kind'],r['width'],r['material'])for r in A],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.parse_args();preflight()
