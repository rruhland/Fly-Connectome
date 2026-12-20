"""CL670. Reissue feedback and compare stable outcomes."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import velocity_lessons_score as proof,joint_conditioning as job
from .joint_conditioning import ROOT,ROLES


def measures(rows):
    result = proof.stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    first = np.array([r['game']<12 for r in rows])
    for i,k in enumerate(ROLES):
        d = a[:,i,0].astype(int)-a[:,1,0]
        result[k].update(halves=[int(d[f].sum()) for f in (first,~first)],
            saved=int((d>0).sum()),displaced=int((d<0).sum()),
            changed=sum(r['change'][i]>1.e-6 for r in rows))
    v,b = result['joint'],result['untouched']
    passed = (v['legal']>=b['legal']+3 and v['stable']>=b['stable']+2 and min(v['halves'])>0 and
              all(v['legal']>result[k]['legal'] for k in ROLES[3:]))
    return dict(result=result,passed=passed)


def report():
    def pins(files):
        return proof.audit.pins(files|{Path(proof.__file__),Path(__file__)})
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,measures=measures,
                        forecast=lambda m:dict(cues=len(m.keys),mixed=int((np.ptp(m.y,axis=1)>0).sum()))):
        proof.report()


if __name__=='__main__':
    report()
