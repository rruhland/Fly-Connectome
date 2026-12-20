"""CL684. Compare embodied queries to the same memory without body history."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import body_attention as job,velocity_lessons_score as proof
from .body_attention import ROOT,ROLES,example


def measures(rows):
    result = proof.stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows],bool)
    first = np.array([r['game']<12 for r in rows])
    comparisons = {}
    for index in (2,3,5,6):
        d = a[:,4,0].astype(int)-a[:,index,0]
        s = a[:,4].all(1).astype(int)-a[:,index].all(1)
        halves = [int(d[x].sum()) for x in (first,~first)]
        comparisons[ROLES[index]] = dict(saved=int((d>0).sum()),lost=int((d<0).sum()),halves=halves,
            stable_saved=int((s>0).sum()),stable_lost=int((s<0).sum()),passed=bool(
                d.sum()>=3 and s.sum()>=2 and min(halves)>=0 if index in (2,3) else d.sum()>0))
    return dict(result=result,comparisons=comparisons,passed=all(r['passed'] for r in comparisons.values()))


def report():
    extra = {Path(__file__),Path(proof.__file__)}
    def counts(m):
        return dict(launches=len(m.train),keys=len(m.models[3].keys))
    def pins(files):
        return proof.audit.pins(files|extra)
    original = proof.check
    previous = {}
    def check(r,case,train,limits,model):
        slot = r['slot']
        if slot not in previous:
            path = example.ROOT/f'case-{slot}.json.gz'
            extra.add(path)
            previous[slot] = iter(proof.worker._read(path)['rows'])
        before = next(previous[slot])
        assert before['key']==r['key']
        for k in ('u','q','steps','awards'):
            np.testing.assert_array_equal(before[k][5],r[k][2])
        return original(r,case,train,limits,model)
    with patch.object(job,"Readout",job.Bank,create=True),patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,measures=measures,pins=pins,check=check,forecast=counts):
        proof.report()


if __name__=='__main__':
    report()
