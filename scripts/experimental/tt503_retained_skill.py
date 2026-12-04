"""Check a fresh-panel improvement against the original 24 complete TT489 streaks."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt503_factored_servo as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=study.ROOT/"retention"


def seal():
    source=study.incumbent.seal()
    ROOT.mkdir(exist_ok=True)
    p=dict(source,assessment_rule="If a fixed TT503 candidate raises the 24-start fresh median without adding "
           "zero streaks, or cuts zeros without a lower median, play that candidate on ALL 24 earlier TT489 "
           "streaks. Compare current and historic protection point by point. Phased is the predetermined "
           "primary. Pooled was expanded after eight, and requires the same guard on its subsequent 16 "
           "as well as the 24 combined. This rule is recorded while the new matches are still in progress.",
           source_plan=_hash(study.incumbent.PLAN),candidate_plan=_hash(study.PLAN),weights=_hash(study.WEIGHTS),
           code=_hash(Path(__file__)))
    file=ROOT/"protocol.json"
    if file.exists() and _read(file)!=p:
        raise ValueError("Changed retention enrollment or rule")
    _write(file,p)
    return file


def better(old,new):
    a,b=np.median(old),np.median(new)
    z,w=old.count(0),new.count(0)
    return (b>a and w<=z) or (b>=a and w<z)


def run(core):
    plan_path=seal()
    d=_read(study.ROOT/"results.json")["roles"]
    old=d["residual"]["scores"]
    full=_read(study.ROOT/"pooled-extension"/"results.json")["subsequent"]
    candidates=[]
    if better(old,d["phased"]["scores"]):
        candidates.append("phased")
    if better(old[8:],full) and better(old,d["pooled"]["scores"]+full):
        candidates.append("pooled")
    _write(ROOT/"qualification.json",dict(candidates=candidates))
    if not candidates:
        return
    b=study.base
    inc=study.incumbent
    b.source.motor.worker([core])
    source=b.seal()
    c=next(c for c in source["held"] if c["id"]==10151)
    def sentinel():
        with patch.object(b.source,"far",b.local.partner),patch.object(b.local.court.actor,"Player",b.Player):
            rec=b.local.court.native(c,source["shots"]["10151"],"residual")["record"]
        old=_read(b.ROOT/"held-10151-residual.json.gz")
        if any(digest_json(rec[k])!=digest_json(old[n]) for k,n in
               (("actions","commands"),("events","events"),("placements","placements"))):
            raise ValueError("Known native reference failed")
    sentinel()
    history=_read(inc.ROOT/"results.json")["roles"]["residual"]["scores"]
    capital={}
    for role in candidates:
        values=[]
        with patch.object(inc,"ROOT",ROOT),patch.object(inc,"PLAN",plan_path),patch.object(inc.student,"Player",study.Player):
            for i in range(24):
                _,_,v=inc.play((i,role))
                values.append(v)
                print(role,i,v,flush=True)
        capital[role]=dict(values=values,total=sum(values),median=float(np.median(values)),zeros=values.count(0),
                          improved=sum(n>o for n,o in zip(values,history)),shortened=sum(n<o for n,o in zip(values,history)))
    sentinel()
    _write(ROOT/"results.json",dict(prior_scores=history,candidates=capital))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","run"))
    parser.add_argument("--core",type=int,default=0)
    args=parser.parse_args()
    if args.mode=="seal":
        seal()
    else:
        run(args.core)
