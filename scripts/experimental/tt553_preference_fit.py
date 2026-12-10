"""Fit zero-biased direct corrections from physically better pupil-local assistance."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import numpy as np

from . import tt553_relative_practice as R
from .tt4_transfer_trial import _read, _write, _hash

ROOT=R.ROOT
TRAIN=ROOT/"direct-checkpoint.json.gz"
DIAG=ROOT/"held-receipt-support.json"
SIGMA=.61
SUPPORT=.92
MOTOR_RADIUS=.83

# Onset feature weights emphasize the received shot and current measured body
# rather than aiming for an unpublished latent target or memorizing a release.
ANCESTOR=np.r_[np.ones(6),np.full(5,.40),np.full(5,.55),np.full(5,.35),np.full(5,.42)]


def motor_delta(z):
    return np.asarray(z["issued"])-np.asarray(z["base"])


def effort(branch):
    a=[motor_delta(z)[:5] for z in branch["public_issued"] if z["inward"]]
    if not a:return float('inf')
    return float(np.sqrt(np.mean(np.asarray(a)**2)))


def examples(p):
    audit=_read(R.RESULT)
    if not audit["advance"] or audit["n"]!=16:raise ValueError("First complete actual relative preference course")
    out=[]
    for c,d in zip(p["assignments"],audit["rows"],strict=True):
        branches={r:_read(R.role_path(c,r)) for r in R.DOSES}
        branch=branches["half"]
        if branch["cut"] is None:continue
        higher=[r for r,v in d["value"].items() if v is not None and v>0]
        if higher:
            best=max(d["value"][r] for r in higher)
            trial=min((r for r in higher if d["value"][r]==best),key=lambda r:effort(branches[r]))
            branch=branches[trial]
            samples=[dict(feature=z["feature"],delta=motor_delta(z)[:5].tolist())
                     for z in branch["public_issued"] if z["inward"]]
            value=float(best)
            if not samples:trial=None;value=0.
        else:
            samples=[];value=0.;trial=None
        # A tied legal receipt or an empirically better original return is a zero
        # anchor. A branch pair that never reached a scorable alternative is missing,
        # not evidence that stock was preferable.
        if not any(v is not None for v in d['value'].values()):continue
        out.append(dict(id=c['id'],leg=c['leg'],paid=c['paid'],anchor=branch['cut']['key'],
                        value=value,chosen=trial,samples=samples,first_delta=samples[0]['delta'] if samples else [0.]*5,
                        actual_rms_effort=effort(branch) if trial else None))
    return out


class Preference:
    def __init__(self,lessons):
        self.lessons=lessons
        self.anchor=np.asarray([r["anchor"]for r in lessons])
        self.val=np.asarray([r["value"]for r in lessons])
        self.samples=[(np.asarray([z["feature"] for z in r["samples"]]),
                       np.asarray([z["delta"]for z in r["samples"]]))
                      for r in lessons]

    def gate(self,key):
        d=np.sqrt(np.mean(((self.anchor-key)*ANCESTOR)**2,axis=1))
        ok=d<SUPPORT
        w=np.exp(-.5*(d/SIGMA)**2)*ok
        positive=self.val>0.
        yes=bool(sum(ok&positive)>=2 and np.sum(w[positive])>1.05+np.sum(w[~positive]))
        return w if yes else None

    def residual(self,key,w):
        if w is None:return np.zeros(5)
        out=np.zeros(5);den=.50+sum(w[self.val==0.])
        for j,(x,v) in enumerate(self.samples):
            if not len(x) or w[j]<=0.:continue
            dist=np.sqrt(np.mean(((x-key)*ANCESTOR)**2,axis=1))
            i=int(np.argmin(dist))
            if dist[i]>=MOTOR_RADIUS:continue
            m=w[j]*np.exp(-.5*(dist[i]/.48)**2)
            out+=v[i]*m;den+=m
        return out/den


def fit():
    p=R.seal()
    lessons=examples(p)
    rows=[]
    for r in lessons:
        m=Preference([q for q in lessons if q["id"]!=r["id"]])
        feature=np.asarray(r["anchor"])
        w=m.gate(feature);z=m.residual(feature,w)
        chosen=w is not None and float(np.max(abs(z)))>.025
        expected=np.asarray(r["first_delta"])
        direction=float(np.dot(expected,z)/max(np.linalg.norm(expected)*np.linalg.norm(z),1.e-9))
        rows.append(dict(id=r["id"],leg=r["leg"],paid=r["paid"],target_value=r["value"],applied=chosen,
            support=int(np.sum(w>0)) if w is not None else 0,predicted=z.tolist(),
            first_contrast_cosine=direction,expected=expected.tolist()))
    gate=dict(two_corroborated_active=sum(q["applied"] and q["target_value"]>0 and q["first_contrast_cosine"]>0 for q in rows)>=2,
              at_most_one_paid_unsupported_change=sum(q["applied"] and q["paid"] and q["target_value"]==0 for q in rows)<=1)
    result=dict(schema="tt553-relative-practice-direct",enrollment_sha256=_hash(R.PLAN),
        practice_receipt_sha256=_hash(R.RESULT),policy_src_sha256=_hash(Path(__file__)),
        lessons=lessons)
    _write(TRAIN,result)
    _write(DIAG,dict(model_sha256=_hash(TRAIN),advance=all(gate.values()),gate=gate,rows=rows,
        note="Evidence of support and separate-source physical preference, not paid score of this candidate's unissued predictions. Actual full games are required for a deployment claim."))
    print("TT553 held support",gate,flush=True)


class Player(R.S.C.servo.Expanded):
    """Current direct optical/body feedback. Teacher class is never allocated here."""
    def __init__(self, role="learned", checkpoint=None):
        super().__init__("phased")
        self.mode=role
        init=_read(TRAIN) if checkpoint is None else checkpoint
        self.performance=Preference(init["lessons"]) if role=="learned" else None
        self.q_last=None
        self.t=0
        self.armed=True
        self.cue=None
        self.onsets=[]
        self.fallback=0

    def command(self,x,q,ref,stride,lo,hi):
        now=process_time()
        _,_,_,age,target=self.inputs(x,q,ref)
        u=R.rails.limit_target(target,ref,stride,lo,hi)
        issued=u.copy()
        if x is not None and x[4]>.88:
            self.armed=True;self.cue=None
        if x is not None and age==0 and self.armed:
            self.armed=False
            key=R.features(x,q,ref,u,q if self.q_last is None else self.q_last)
            self.cue=self.performance.gate(key) if self.performance else None
        if self.cue is not None and x is not None and x[4]<-.70:
            a=R.features(x,q,ref,u,q if self.q_last is None else self.q_last)
            z=self.performance.residual(a,self.cue)
            issued[:5]=R.rails.limit_signed(u[:5]+z,ref[:5],stride[:5],lo[:5],hi[:5])
            self.onsets.append(dict(t=self.t,max_delta=float(np.max(abs(issued-u))),
                stock=u.tolist(),issued=issued.tolist()))
        else:self.fallback+=1
        self.t+=1;self.calls+=1;self.q_last=q.copy();self.cpu+=process_time()-now
        return issued


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.parse_args();fit()
