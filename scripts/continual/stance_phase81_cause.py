"""Mechanical contrasts on unchanged relative requests, conditional on no clipping."""
from pathlib import Path
from time import process_time

from . import stance_phase81_cross as cross
from .stance_phase81_cross import ROOT,study,delivery


def contrasts(groups):
    out={}
    for choice in ("frozen","carry"):
        a,b=[groups[k+"_with_"+choice] for k in ("frozen","carry")]
        for x,y in zip(a,b,strict=True):
            assert (x["i"],x["j"])==(y["i"],y["j"])
        unclipped=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if not (x["changed"] or y["changed"])]
        out[choice]={}
        for key,rows in (("all",range(len(a))),("unclipped",unclipped)):
            left,right=([seq[i] for i in rows] for seq in (a,b))
            out[choice][key]=dict(original_posture=cross.summary(left),updated_posture=cross.summary(right),
                 gained=sum(y["score"]>=2>x["score"] for x,y in zip(left,right,strict=True)),
                 lost=sum(x["score"]>=2>y["score"] for x,y in zip(left,right,strict=True)))
    return out


def main():
    t=process_time()
    recorded=ROOT/"transfer.json.gz"
    active=ROOT/"cross.json.gz"
    older=delivery.read(recorded)["controls"]
    evidence={}
    for i in range(study.ROOMS):
        p,_,kernel=study.setup("transfer",i)
        match={name:[r for r in older[k] if r["i"]==i]
               for name,k in (("frozen","earlier_frozen"),("carry","earlier"))}
        for posture in cross.ROLES:
            for policy in cross.ROLES:
                rows=cross.simulate(p,kernel,match[policy],match[posture],posture==policy)
                evidence.setdefault(posture+"_with_"+policy,[]).extend(rows)
    scores=dict(original=contrasts(evidence),phase=contrasts(delivery.read(active)["panels"]["transfer"]))
    files={Path(__file__),ROOT/"CAUSE.md",Path(cross.__file__),recorded,active,*study.sources()}
    print(scores,process_time()-t,flush=True)
    delivery.store(ROOT/"cause.json.gz",dict(earlier=evidence,comparisons=scores,
                        cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    main()
