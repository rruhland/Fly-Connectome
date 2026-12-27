"""CL1929. Reissue the learned early and later rate fields in sequence."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import impact_coverage_score as prev, joint_surplus_fit as later, early_recoil as actor
from .impact_coverage_score import pair,films,sessions,weak,strong

ROOT = Path("artifacts/cl1929_early_recoil")
RESULT = ROOT/"results.json.gz"


def trial(k,i,film,e,ref,a,b,play,sim):
    x = e["control"]
    h = e["horizon"]
    early = prev.actor.apply(x,h,a[None])[0]
    recovery = later.actor.rates(x,h,0,b[None])[0]
    reads = np.array([f["i"]/30. for f in e["frames"]])
    t,r = actor.cue(film["detections"])
    batch = actor.command(x,early,recovery,reads,t,r)
    batch = np.concatenate([batch,batch[3:4]])
    # CL1926 appends a frozen-after-Ready copy of the last readout.
    roles = (*actor.NAMES[:-1],"duplicate","fixed")
    with (patch.object(prev,"ROLES",roles),patch.object(prev,"actor",SimpleNamespace(apply=lambda *_:batch))):
        result = prev.score(k,i,film,e,None,play,sim,ref)
    duplicate = result.pop("duplicate")
    np.testing.assert_array_equal(duplicate["pitch"],result["replace"]["pitch"])
    if t is not None:
        for role in actor.NAMES[2:7]:
            j = int(30*t+1.e-6)-1
            assert film['trace'][16+j]['i']==j+1
            np.testing.assert_array_equal(result[role]["pitch"][:j],result["broad"]["pitch"][:j])
    result.update(cue=t,ratio=r)
    return result


def main():
    files = [Path(__file__),Path(actor.__file__),ROOT/"PROTOCOL.md",prev.MODEL,prev.RESULT,later.MODEL,
             *(Path(m.__file__) for m in (prev,prev.actor,later,later.actor,actor.camera,weak,strong))]
    a = np.array(pair.read(prev.MODEL)["models"]["broad"]["w"])
    b = np.array(pair.read(later.MODEL)["models"]["independent"]["w"])
    check = pair.read(prev.RESULT)["rows"]
    rows = {}
    with pair.runtime() as (play,sim):
        for exp in (weak,strong):
            for k,i,f,e,ref in prev.challenge(exp,files):
                rec = trial(k,i,f,e,ref,a,b,play,sim)
                match = next(q for q in check[k] if q["i"]==i)
                np.testing.assert_array_equal(match["broad"]["pitch"],rec["broad"]["pitch"])
                rows.setdefault(k,[]).append(rec)
    report = {}
    for k,group in rows.items():
        print(k,pair.cpu(),flush=True)
        report[k] = {name:prev.report(group,name) for name in actor.NAMES}
    sessions.base.write(RESULT,dict(rows=rows,report=report,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
