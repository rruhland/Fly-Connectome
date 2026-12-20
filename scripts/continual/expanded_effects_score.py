"""CL673. Verify data separation and movement reissue."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import velocity_lessons_score as proof,expanded_effects as job
from .expanded_effects import ROOT,ROLES


def measures(rows):
    result = proof.stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows],bool)
    first = np.array([r['game']<12 for r in rows])
    opening = np.array([r['leg']==0 for r in rows])
    for i,k in enumerate(ROLES):
        d = a[:,i,0].astype(int)-a[:,1,0]
        result[k].update(halves=[int(d[f].sum()) for f in (first,~first)],
            saved=int((d>0).sum()),displaced=int((d<0).sum()),
            opening=int(a[opening,i,0].sum()),opening_stable=int(a[opening,i].all(1).sum()),
            later=int(a[~opening,i,0].sum()),later_stable=int(a[~opening,i].all(1).sum()))
    passed = {}
    b = result['untouched']
    for k in ('expanded','paired'):
        v = result[k]
        passed[k] = (v['legal']>=b['legal']+4 and v['stable']>=b['stable']+3 and min(v['halves'])>0
            and v['opening_stable']>=b['opening_stable'] and (k!='paired' or v['legal']>result['rotated']['legal']))
    return dict(result=result,passed=passed)


def report():
    def pins(files):
        return proof.audit.pins(files|{Path(proof.__file__),Path(__file__)})
    def counts(m):
        return dict(launches=len(m.train),keys=[len(a.keys) for a in (m,*m.models)],
                    nonzero=int(m.models[-2].effects.any(axis=(1,2,3)).sum()))
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,measures=measures,forecast=counts):
        proof.report()


if __name__=='__main__':
    report()
