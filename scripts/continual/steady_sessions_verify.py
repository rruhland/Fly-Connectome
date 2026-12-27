"""CL1938. Independently issue and grade complete histories, including holds."""
from pathlib import Path
from time import monotonic,sleep
from unittest.mock import patch
import numpy as np
from . import steady_sessions as study
from .steady_sessions import audit, exp, source, pair, films, sessions, MATERIALS, NAMES, RESULT

ORIGINAL = audit.readout


def readout(e,k):
    b = ORIGINAL(e,"rehearsal")
    if k=="rehearsal" or not e["frames"]:
        return b
    return source.fit.actor.apply(b[0],e["frames"][0]["choice"]["originalH"],np.array([source.weights()]))


def verify(i,k,law,files,constants,screen):
    file = study.path(i,k,law)
    cost = file.with_name("cost-"+file.name.removesuffix(".gz"))
    deadline = monotonic()+240
    while not cost.exists():
        if monotonic()>deadline:
            raise FileNotFoundError(cost)
        sleep(.5)
    with study.config(i,k,law):
        r,proof,_,state = audit.source.old.verify(i,exp.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==study.FIRST+i
        if i>=24:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
            return r,proof,None
        p = audit.source.old.mechanics(i,r,constants)
        np.testing.assert_allclose(p[128:138].reshape(2,5)[:,:3],study.tool(i),atol=1.e-14,rtol=0.)
        e = audit.source.bench.prepare(i,r,p,state,exp.study.law("online"),screen)
    return r,proof,e


def main():
    files = [*study.inputs(),Path(__file__),Path("scripts/continual/drive_loop.cpp"),
             *(Path(m.__file__) for m in (audit.source,audit.source.old,audit.source.bench,
              audit.grade,audit.motion_alternative,audit.actor,pair.common))]
    constants = audit.source.old.archive.sim.constants()
    screen = audit.source.bench.governor.screen.weights()
    rows,proofs = [],[]
    with pair.runtime() as (play,sim),patch.object(audit,"readout",readout):
        for i in range(26):
            for law in MATERIALS if i<24 else MATERIALS[:1]:
                batch = [verify(i,k,law,files,constants,screen) for k in NAMES]
                before = audit.before(batch[0][0],batch[1][0])
                proofs.extend(v[1] for v in batch)
                if i>=24:
                    assert before["first_command"] is None
                    continue
                stop = min(e["stop"] for _,_,e in batch)
                row = dict(i=i,panel=law,level=study.profile(i,law)[-1],seed=study.FIRST+i,
                           intervention=study.intervention(i),**before)
                for k,(r,_,e) in zip(NAMES,batch,strict=True):
                    row[k] = audit.replay(k,r,e,stop,play,sim)
                assert row["rehearsal"]["start"]==row["broad"]["start"]
                np.testing.assert_array_equal(row["rehearsal"]["state"],row["broad"]["state"])
                print(i,law,[int(row[k]["n"]) for k in NAMES],pair.cpu(),flush=True)
                rows.append(row)
    sessions.base.write(RESULT,dict(rows=rows,proofs=proofs,pins=films.src.pins(files),
                        generation=sum(s["cpu"] for s in proofs),cpu=pair.cpu()))


if __name__=="__main__":
    main()
