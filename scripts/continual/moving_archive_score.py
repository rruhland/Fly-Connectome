"""CL690. Reconstruct commands and compare across different parts of the roster."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import moving_archive as job,velocity_lessons_score as proof
from .moving_archive import ROOT,ROLES


def measures(rows):
    result = proof.stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    first = np.array([r['game']<12 for r in rows])
    opening = np.array([r['leg']==0 for r in rows])
    ordinary = np.array([r['key'][5]>=-.7 for r in rows])&~opening
    ids = np.array([r['id'] for r in rows])
    fault = ~a[:,2,0]
    stable = a.all(2)
    for i,k in enumerate(ROLES):
        d = a[:,i,0].astype(int)-a[:,2,0]
        result[k].update(halves=[int(d[f].sum()) for f in (first,~first)],
            saved=int((d>0).sum()),displaced=int((d<0).sum()),
            stable_rescues=int((fault&stable[:,i]).sum()),stable_loss=int((stable[:,2]&~stable[:,i]).sum()))
    absolute = stable[:,[4,5,8,9]].any(1)
    other = stable[:,[3,6,7,10]].any(1)
    saved = fault&absolute
    coverage = dict(absolute=int(saved.sum()),ordinary=int((saved&ordinary).sum()),
        unique=int((saved&~other).sum()),controls=int((fault&other).sum()),
        launches=np.unique(ids[saved]).tolist(),
        keys=[[r['id'],r['leg']] for r,win in zip(rows,saved,strict=True) if win])
    passed = (coverage['absolute']>=4 and len(coverage['launches'])>=3 and
              coverage['unique']>=2 and coverage['ordinary']>=2)
    return dict(result=result,coverage=coverage,passed=passed)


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
        return dict(launches=len(m.train),keys=m.counts)
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,measures=measures,forecast=counts):
        proof.report()


if __name__=='__main__':
    report()
