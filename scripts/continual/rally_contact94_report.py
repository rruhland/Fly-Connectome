"""CL2094. Distinguish useful public anticipation from useful late intervention."""
from pathlib import Path
import numpy as np

from . import rally_contact94_sign as sign,rally_contact94_diagnose as diagnosis
from .rally_contact94_sign import ROOT,study,trial,score,prior,checked

OUT = ROOT/"summary.json"


def paired(rows,role):
    changed = [r for r in rows if r["roles"][role]!="archive"]
    cases = []
    for r in changed:
        a,b=score.grade(r,"archive"),score.grade(r,role)
        info=r["issued"][role]
        common=a["hit"] and b["hit"]
        delta=None
        if common:
            delta=np.array([1000.*(b["exit"][8]-a["exit"][8]),
                b["exit"][3]-a["exit"][3],b["exit"][4]-a["exit"][4]])
        cases.append(dict(index=r["index"],branch=r["branch"],prior=a["win"],after=b["win"],
                          contact_before=a["hit"],contact_after=b["hit"],
                          radius_mm=1000.*np.linalg.norm(info["estimate"]),
                          lead=r["actual"]["clock"]-info["at"] if a["hit"] else None,
                          delta=delta))
    effects = {}
    for name,select in (("all",lambda r:True),("wins",lambda r:r["prior"]),
                        ("losses",lambda r:not r["prior"])):
        selected = [r for r in cases if select(r)]
        diffs = np.array([r["delta"] for r in selected if r["delta"] is not None])
        both = len(diffs)
        effects[name] = dict(n=len(selected),common=both,
                             new_hits=sum(r["contact_after"] and not r["contact_before"] for r in selected),
                             lost_hits=sum(r["contact_before"] and not r["contact_after"] for r in selected),
                             inward=(diffs[:,0]<0.).sum() if both else 0,
                             improved_1mm=(diffs[:,0]<-1.).sum() if both else 0,
                             q=np.percentile(diffs,[10,50,90],axis=0) if both else None,
                             mean=np.mean(diffs,axis=0) if both else None)
    return dict(metrics=effects,records=cases)


def main():
    files = {Path(__file__)}
    changes = {}
    for src,roles in [(trial.DEVELOP,["small","large"]),(study.STUDY,["protect","pace"]),
                      (sign.PILOT,["protect","pace"]),(prior.TEST,["carry"]),(sign.TEST,["carry"])]:
        d = checked(src,files)
        changes[src.name] = {k:paired(d["rows"],k) for k in roles}
        print(src.name,{k:v["metrics"]["all"] for k,v in changes[src.name].items()})
    stages={}
    for path in sorted(ROOT.iterdir()):
        if path.suffix not in (".gz",".json") or path==OUT:
            continue
        report=checked(path,files)
        if path.name=="reissue-corrected.json":
            # The repeat reissue is in the same process and includes this elapsed time.
            continue
        stages[path.name]=report["cpu"]
    result=trial.history.cpu()+sum(stages.values())
    print("retained",result)
    trial.save(OUT,files,retained=result,stages=stages,effects=changes)


if __name__=="__main__":
    main()
