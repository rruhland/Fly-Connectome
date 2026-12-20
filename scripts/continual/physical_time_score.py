"""CL689. Reconstruct commands and compare across different parts of the roster."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import physical_time as job,velocity_lessons_score as proof
from .physical_time import ROOT,ROLES


def measures(rows):
    result = proof.stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    first = np.array([r['game']<12 for r in rows])
    opening = np.array([r['leg']==0 for r in rows])
    slow = np.array([r['key'][2]>=.60 for r in rows])
    for i,k in enumerate(ROLES):
        d = a[:,i,0].astype(int)-a[:,2,0]
        result[k].update(halves=[int(d[f].sum()) for f in (first,~first)],
            saved=int((d>0).sum()),displaced=int((d<0).sum()),slow_n=int(slow.sum()),
            slow=int(a[slow,i,0].sum()),slow_stable=int(a[slow,i].all(1).sum()),
            opening_stable=int(a[opening,i].all(1).sum()))
    b,v = result['stable_only'],result['both']
    passed = (v['legal']>=b['legal']+3 and v['stable']>=b['stable']+3 and min(v['halves'])>0
              and v['opening_stable']>=b['opening_stable'])
    return dict(result=result,passed=passed)


def report():
    def pins(files):
        return proof.audit.pins(files|{Path(proof.__file__),Path(__file__)})
    def counts(m):
        for i in range(4):
            current,old = (proof.worker._read(root/f'case-{i}.json.gz') for root in (ROOT,job.bank.ROOT))
            for r,s in zip(current['rows'],old['rows'],strict=True):
                assert r['key']==s['key']
                for field in ('u','q','steps','awards'):
                    np.testing.assert_array_equal(r[field][2],s[field][5])
        return dict(launches=len(m.train),keys=len(m.models[3].keys))
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,measures=measures,forecast=counts):
        proof.report()


if __name__=='__main__':
    report()
