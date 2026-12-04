"""One fixed-release dose witness of the motor action actually earned in TT473."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import tt473_induced_receives as e, tt473_induced_report as report
from .tt4_transfer_trial import _hash, _read, _write

MIXTURES=(.13,.23,.28,.33,.49,.76)


def seal():
    d=_read(e.ROOT/"practice.json.gz")
    acquired=next(z for z in d["rows"] if z["assignment"]["card"]["id"]==3079)
    assert acquired["level"]=="learned" and acquired["assignment"]["alpha"]==.30
    paid=acquired["trials"][-1]["compare"]
    assert paid["exact_second"] and paid["before"]==0 and paid["after"]==1
    p=dict(acquired=3079,alpha_train=.30,mixtures=MIXTURES,proven_coefficients=acquired["target"],
           training_sha256=_hash(e.ROOT/"practice.json.gz"),assignment=acquired["assignment"],
           source_protocol=_hash(e.PLAN),program_sha256=_hash(Path(__file__)),
           purpose="Candidate reproduces the continuous tapered movement at the full earned gain; no fitted gate. "
                   "Every mixture separated from the own first shot has both arms. This is fixed-launch physical "
                   "robustness, not a held launch or proof of the fitted readout.")
    src=e.ROOT/"neighborhood-plan.json"
    if not src.exists():
        _write(src,p)
    assert _read(src)==dict(p,mixtures=list(MIXTURES))
    return p,acquired


def run(core):
    p,acquired=seal();source=_read(e.PLAN)
    e.POSE=e.first.body.map_board()
    prior=_read(e.first.PRIOR);opening=e.first.Memory(prior["rows"],prior["inverse"])
    e.M.worker([core])
    basis=np.asarray(source["basis"]);s=source["shots"]["3079"]
    out=e.ROOT/"neighborhood.json.gz"
    d=_read(out) if out.exists() else dict(protocol=_hash(e.ROOT/"neighborhood-plan.json"),rows=[])
    assert d["protocol"]==_hash(e.ROOT/"neighborhood-plan.json")
    assert [q["alpha"] for q in d["rows"]]==list(MIXTURES[:len(d["rows"])])
    ref=acquired["baseline"]
    for alpha in MIXTURES[len(d["rows"]):]:
        a=dict(p["assignment"],alpha=alpha)
        b=e.rollout(a,s,basis,opening,e.zero)
        t=e.rollout(a,s,basis,opening,lambda _:p["proven_coefficients"])
        q=e.compare(b,t);r=e.receipts(t)
        row=dict(alpha=alpha,before=b,after=t,compare=q,baseline_second=e.fingerprint(b,1),
                 differs_from_acquired=e.fingerprint(b,1)!=e.fingerprint(ref,1),next_delta=report.receipt_shift(ref,b),
                 answered_second=len(r)>1 and bool(r[1]["powered"]),
                 won_on_second=len(r)>1 and bool(r[1]["won_on_return"]))
        d["rows"].append(row);_write(out,d)
        print("TT473 neighborhood",alpha,q,row["next_delta"],row["answered_second"],row["won_on_second"],flush=True)
    n=d["rows"]
    _write(e.ROOT/"neighborhood-summary.json",dict(provenance=_hash(out),mixes=len(n),rows=[
           {k:v for k,v in r.items() if k not in ("before","after")} for r in n],
           physically_distinct_following_balls=len({r["baseline_second"] for r in n if r["baseline_second"] is not None}),
           exact_rescues=sum(r["compare"]["exact_second"] and r["compare"]["before"]==0. and r["compare"]["after"]==1.
                            for r in n),
           exact_regressions=sum(r["compare"]["exact_second"] and r["compare"]["before"]==1. and r["compare"]["after"]==0.
                                for r in n)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","run"))
    p.add_argument("--core",type=int,default=2)
    a=p.parse_args()
    if a.mode=="seal":seal()
    else:run(a.core)
