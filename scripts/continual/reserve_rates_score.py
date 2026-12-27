"""CL1932. Current camera evidence, motor and timing controls on four panels."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import reserve_rates_fit as fit, impact_coverage_score as prev, switch_evidence as later
from .reserve_rates_fit import pair,films,sessions,actor,MODEL,RESULT

ROLES = ("base","broad","swap","original","transplant","current","fixed")


def replay(k,i,f,e,ref,weights,play,sim):
    fit.prepare(f,e)
    response = actor.recover(e["broad"],e["horizon"],*e["cue"],weights)
    familiar = actor.recover(e["control"],e["horizon"],*e["cue"],weights[1:2])
    batch = np.concatenate([e["control"][None],e["broad"][None],response[:1],familiar,response[1:]])
    with (patch.object(prev,"ROLES",ROLES),patch.object(prev,"actor",SimpleNamespace(apply=lambda *_:batch))):
        row = prev.score(k,i,f,e,None,play,sim,ref)
    cut,r,s = e["cue"]
    if row["start"] is not None:
        t = row["start"]+cut
        for name in ("swap","transplant","current"):
            np.testing.assert_array_equal(row[name]["pitch"][:t],row["broad"]["pitch"][:t])
            if r is None or r<.58:
                np.testing.assert_array_equal(row[name]["pitch"],row["broad"]["pitch"])
    return dict(row,cue=e["cue"])


def report(rows,k):
    d = prev.report(rows,k)
    d["robust"] = [sum(min(r[k][field])>=3 for r in rows) for field in ("shifts","upper")]
    return d


def main():
    files = [Path(__file__),MODEL,fit.prior.MODEL,fit.warm.MODEL,prev.prior.fitpath("rehearsal"),
             *(Path(m.__file__) for m in (fit,prev,later,actor,prev.strong,prev.weak,prev.motion_alternative))]
    data = pair.read(MODEL)["models"]
    w = np.array([fit.start(),data["control"]["w"],data["broad"]["w"]])
    rows = {}
    with pair.runtime() as (play,sim):
        for law,i,f,e in fit.prior.examples(files,False):
            rows.setdefault("later",[]).append(replay(law,i,f,e,None,w,play,sim))
        for exp in (prev.weak,prev.strong):
            for k,i,f,e,ref in prev.challenge(exp,files):
                rows.setdefault(k,[]).append(replay(k,i,f,e,ref,w,play,sim))
        with later.active(),patch.object(prev.strong,"RESULT",later.RESULT):
            for k,i,f,e,ref in prev.challenge(prev.strong,files):
                rows.setdefault("new_"+k,[]).append(replay(k,i,f,e,ref,w,play,sim))
    reports = {}
    for k,group in rows.items():
        print(k,len(group),pair.cpu(),flush=True)
        reports[k] = {name:report(group,name) for name in ROLES}
    sessions.base.write(RESULT,dict(rows=rows,report=reports,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
