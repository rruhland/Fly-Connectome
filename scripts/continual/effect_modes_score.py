"""CL658. Verify movement diversity and attainable recovery."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import velocity_lessons_score as proof, effect_modes as job
from .effect_modes import ROOT,ROLES
from .bridge_score import stats


def measures(rows):
    a = np.array([r['awards'] for r in rows])
    y = a[:,1:,0]
    stable = a[:,1:].all(2)
    failed = ~y[:,0]
    saved = stable.any(1)&failed
    first = np.array([r['game']<12 for r in rows])
    split = int((y.any(1)&~y.all(1)).sum())
    halves = [int(saved[g].sum()) for g in (first,~first)]
    result = stats(rows,ROLES)
    for i,k in enumerate(ROLES):
        result[k].update(stable_gain=int((failed&a[:,i].all(1)).sum()),
                saved=int((failed&a[:,i,0]).sum()),lost=int((~failed&~a[:,i,0]).sum()))
    print(halves,split,int(y.any(1).sum()),int(stable.any(1).sum()))
    return dict(result=result,halves=halves,split=split,nominal=int(y.any(1).sum()),
        stable=int(stable.any(1).sum()),passed=min(halves)>=2 and sum(halves)>=6 and split>=20)


def report():
    def pins(files):
        return proof.audit.pins(files|{Path(proof.__file__),Path(__file__)})
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,
                        measures=measures,forecast=lambda model:model.variance.tolist()):
        proof.report()


if __name__=='__main__':
    report()
