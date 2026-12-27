"""CL1921. Recreate the new histories and check both blade modes before scoring."""
from pathlib import Path
import numpy as np

from . import contact_response_panel as panel, recognize_motion_score as old
from .contact_response_panel import PLAN, RESULT, PANEL, films, pair, test
from . import shaft_clock_score as io


def main():
    files = [*panel.inputs(),Path(__file__),Path("scripts/continual/drive_loop.cpp"),
             *(Path(m.__file__) for m in (old,old.prior,old.source,old.source.old,
                                           old.source.bench,old.prior.actor,old.prior.grade,io))]
    constants = old.source.old.archive.sim.constants()
    screen = old.source.bench.governor.screen.weights()
    rows, proofs, holds = [], [], []
    with pair.runtime() as (play,sim):
        for i in range(26):
            mode = test.fresh.mode(i)
            file = PANEL/f"impulse-{i}.json.gz"
            files.append(file)
            impulses = pair.read(file)["impulses"]
            with panel.config(i):
                r,proof,_,state = old.source.old.verify(i,mode,files)
                proofs.append(proof)
                assert not proof["removed"] and r["seed"]==test.FIRST+i
                assert len(impulses)==len(r["contacts"])
                if i>=24:
                    assert r["level"] is None and not any(t["started"] for t in r["trace"])
                    assert not impulses
                    holds.append(r["seed"])
                    continue
                p = old.source.old.mechanics(i,r,constants)
                np.testing.assert_allclose(p[128:138].reshape(2,5)[:,:3],panel.profile(i),rtol=0.,atol=1.e-14)
                e = old.source.bench.prepare(i,r,p,state,test.study.law("online"),screen)
                e["setup"] = pair.fit.law.calibration("constant",.62,2.,0.)
                for hit in impulses:
                    value = test.prior.physics.material.apparent(e["setup"],hit["closing"],hit["radius"])
                    assert abs(value-hit["coefficient"])<1.e-10
                s = old.prior.replay("rehearsal",r,e,e["stop"],play,sim)
                rows.append(dict(i=i,seed=r["seed"],panel="stress",rehearsal=s))
                print(i,round(pair.cpu(),2),flush=True)
    io.save(RESULT,dict(rows=rows,holds=holds,proofs=proofs,pins=films.src.pins(files),
                        generation=sum(p["cpu"] for p in proofs)))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
