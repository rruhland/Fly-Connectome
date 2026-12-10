"""Consolidate measured new learner-body advantages without replacing TT553."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np

from . import tt559_learner_body as R
from . import tt553_preference_fit as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT=R.ROOT
PLAN=ROOT/"direct-protocol.json";MODEL=ROOT/"follow-checkpoint.json.gz";RESULT=ROOT/"held-reached-physical.json"


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p["pins"].items()):raise ValueError("Edited measured correction or direct deployment")
        return p
    q=_read(R.RESULT)
    if not q["all_planned_saved"]:raise ValueError("Complete the fixed attained-state physical comparisons first")
    p=dict(schema="tt559-consolidate-learned-body-control-on-physical-action-cost",
        pins={str(k):_hash(k)for k in (Path(__file__),R.PLAN,R.RESULT,F.TRAIN,Path(F.__file__),R.HALF,R.FULL)},
        rule="Select maximum native achieved current then actual powered following payoff; if equivalent to original motor keep zero. On momentary F state use existing calibrated local preference basis, immutable original learner, direct instantaneous bounded residual around that learner. Enable only after the unchanged original pupil has already materially acted on a preceding inbound visually seen to depart outward, matching the observed training population. Pupil's own optical eligibility, no teacher or scorer while choosing in actual normal play.",
        comparison="Replay exact original reached 24 stock and failed TT553-induced points with all donor examples from the tested release omitted. Physically issue the new residual with the ordinary causal history, restore TT553 for next once settled in this evaluation harness, and compare actual results. Known separate identical lost-stock restoration cuts are not data for fit or average. No threshold sweep.",
        qualify="At least two improvements with at least one real previously missed current ball paid and powered. At most one earlier paid current/following harm. Only then open six to twelve independent fresh whole streak pairs. Mere activation or error target prediction is not payoff.")
    _write(PLAN,p);return p


def fit():
    p=seal();q=_read(R.RESULT);source=R.seal();D=[]
    for c,r in zip(source["cases"],q["rows"],strict=True):
        if r["known_regression"]:continue
        base=_read(R.path(c,"fallback"))
        if base["cut"] is None or not base["matched"]:continue
        role=r["preferred"]
        row=_read(R.path(c,role)) if role else base
        changes=[]
        if role:
            changes=[dict(feature=v["feature"],delta=(np.asarray(v["issued"])-v["base"])[:5].tolist())
                     for v in row["public_issued"]]
        if role and not changes:continue
        D.append(dict(id=c["id"],leg=c["leg"],deep=c["deep"],paid=c["paid"],anchor=row["cut"]["key"],
                     chosen=role,value=row["advantage"] if role else 0.,samples=changes))
    _write(MODEL,dict(protocol_sha256=_hash(PLAN),immutable_base_sha256=_hash(F.TRAIN),
                     by_source=dict(Counter(z["chosen"] or "zero" for z in D)),lessons=D))
    print("TT559 stored actual readout lessons",dict(Counter(z["chosen"] or "zero" for z in D)),flush=True)


class Player:
    """Original acquired TT553 body plus a new optional signed current correction."""
    def __init__(self,role="learner",package=None):
        self.original=F.Player("learned")
        self.extra=None
        if role=="advanced":
            m=package if package is not None else _read(MODEL)
            self.extra=F.Preference(m["lessons"])
        self.armed=True;self.reading=None;self.prev=None
        self.prior_own_changed_receive=False;self.orig_changed_current=False
        self.onsets=[];self.t=0;self.cpu=0.;self.fallback=0

    def command(self,x,q,ref,stride,lo,hi):
        cpu=process_time()
        base=self.original.command(x,q,ref,stride,lo,hi)
        u=base.copy()
        if x is not None and x[4]>.88:
            if x[1]<.90 and self.orig_changed_current:
                self.prior_own_changed_receive=True
                self.orig_changed_current=False
            self.armed=True;self.reading=None
        if x is not None and self.original.prior.age==0 and self.armed:
            self.armed=False
            k=R.R.features(x,q,ref,base,q if self.prev is None else self.prev)
            self.reading=self.extra.gate(k) if self.extra and self.prior_own_changed_receive else None
        if self.original.onsets and self.original.onsets[-1]['t']==self.t:
            self.orig_changed_current|=self.original.onsets[-1]['max_delta']>.025
        if self.reading is not None and x is not None and x[4]<-.70:
            k=R.R.features(x,q,ref,base,q if self.prev is None else self.prev)
            delta=self.extra.residual(k,self.reading)
            u[:5]=R.R.rails.limit_signed(base[:5]+delta,ref[:5],stride[:5],lo[:5],hi[:5])
            self.onsets.append(dict(t=self.t,max_delta=float(np.max(abs(u-base))),stock=base.tolist(),issued=u.tolist()))
        else:self.fallback+=1
        self.prev=q.copy();self.t+=1;self.cpu+=process_time()-cpu
        return u


def result_path(c):return ROOT/f"held-direct-{c['index']:02}.json.gz"


def validate(core):
    p=seal();m=_read(MODEL);R.H.S.C.worker([core]);receipts=[]
    if m["protocol_sha256"]!=_hash(PLAN):raise ValueError("Different correction model")
    for c in R.seal()["cases"]:
        if c.get("known_exact_regression_diagnostic"):continue
        q=_read(R.path(c,"fallback"));out=result_path(c)
        if not q["matched"]:
            r=dict(id=c["id"],width=c["width"],actual_landed_depth=c["actual_landed_depth"],original=q["original"],
                   matched=False,advantage=None,changed_clocks=[],protocol_sha256=_hash(PLAN))
            if not out.exists():_write(out,r)
        elif not out.exists():
            pkg=dict(m,lessons=[v for v in m["lessons"] if v["id"]!=c["id"]])
            r=R.acquire(c,"advanced",model=lambda:Player("advanced",pkg),original_cut=q["cut"])
            r.update(protocol_sha256=_hash(PLAN),width=c["width"],actual_landed_depth=c["actual_landed_depth"],
                     no_fit_from_this_release=True,layer2_training_ids=[v["id"]for v in pkg["lessons"]])
            _write(out,r)
        else:r=_read(out)
        if r["protocol_sha256"]!=_hash(PLAN):raise ValueError("Inconsistent direct validation archive")
        receipts.append(r)
        print("TT559 frozen direct held",c["id"],r["advantage"],len(r["changed_clocks"]),flush=True)
    good=[r for r in receipts if r["advantage"] is not None and r["advantage"]>0]
    bad=[r for r in receipts if r["advantage"] is not None and r["advantage"]<0 and r["original"]["legal"]]
    gates=dict(two_new_actual=len(good)>=2,real_answered_new=any(r["advantage"]==1 and r["graded"]["powered"]for r in good),
               at_most_one_paid_preservation_loss=len(bad)<=1)
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),advance=all(gates.values()),gate=gates,
         rows=[{k:r[k]for k in ("id","width","leg","original","graded","actual_landed_depth","matched","advantage","changed_clocks","cpu_s")if k in r}
               for r in receipts]))
    print("TT559 actually played root-excluded direct qualification",gates,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument("stage",choices=("fit","validate"));a.add_argument("--core",type=int,default=0)
    q=a.parse_args();fit() if q.stage=="fit" else validate(q.core)
