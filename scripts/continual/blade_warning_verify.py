"""CL1927. Independent verification of mechanical and optical trial receipts."""
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import blade_warning_panel as extra, shaft_clock_score as io
from .blade_warning_panel import ROOT, PLAN, RESULT, ROLE, SLOTS, TOOLS, audit, test, LAWS, pair, films


def main():
    files = [*extra.inputs(),Path(__file__),Path("scripts/continual/drive_loop.cpp"),
             *(Path(m.__file__) for m in (io,audit,audit.source,audit.source.old,audit.source.bench,
                    audit.prior,audit.prior.actor,audit.prior.grade,audit.prior.motion_alternative,pair.common))]
    constants = audit.source.old.archive.sim.constants()
    screen = audit.source.bench.governor.screen.weights()
    rows,proofs = [],[]
    with extra.active(),pair.runtime() as (play,sim),patch.object(audit.prior,"readout",audit.readout):
        for i in SLOTS:
            for law in LAWS:
                r,proof,e = audit.verify(i,ROLE,law,files,constants,screen)
                proofs.append(proof)
                p, = e["p"]
                np.testing.assert_allclose(p[128:138].reshape(2,5)[:,:3],TOOLS[i//6],rtol=0.,atol=1.e-14)
                s = audit.prior.replay(ROLE,r,e,e["stop"],play,sim)
                rows.append(dict(i=i,seed=r["seed"],panel=law,rehearsal=s))
                print(i,law,round(pair.cpu(),2),flush=True)
    io.save(RESULT,dict(rows=rows,proofs=proofs,generation=sum(v["cpu"] for v in proofs),
                        pins=films.src.pins(files)))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
