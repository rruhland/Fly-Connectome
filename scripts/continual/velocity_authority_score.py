"""CL656. Optical weak-departure diagnostic and a hindsight action ceiling."""
from itertools import combinations
from pathlib import Path
from statistics import quantiles
from unittest.mock import patch
import numpy as np
from . import velocity_lessons_score as proof, velocity_authority as job
from .velocity_authority import ROOT,ROLES
from .paired_vision import ROOT as DATA
from .bridge_score import stats,digest,worker


def strength(v):
    return v[1]+v[2]


def diagnostic(records):
    correct = wrong = pairs = 0
    first = np.zeros(3,int)
    counts = np.zeros((2,3),int)
    for row in records:
        threshold = quantiles([strength(s['velocity']) for r in records if r['id']!=row['id']
            for s in r['samples'] if s['won'] and s['velocity'] is not None],n=10)[0]
        def low(s):
            return strength(s['velocity'])<threshold
        for s in row['samples']:
            y = int(s['won'])
            counts[y,0] += 1
            if s['velocity'] is not None:
                counts[y,1] += 1
                counts[y,2] += low(s)
        for (i,a),(j,b) in combinations(enumerate(row['samples']),2):
            if a['won']==b['won'] or a['velocity'] is None or b['velocity'] is None:
                continue
            good,bad = (a,b) if a['won'] else (b,a)
            x = low(bad) and not low(good)
            y = low(good) and not low(bad)
            pairs += 1
            correct += x
            wrong += y
            if j==1:
                first += [1,x,y]
    return dict(counts=counts.tolist(),all_pairs=[pairs,correct,wrong],first_two=first.tolist())


def measures(rows):
    result = stats(rows,ROLES)
    a = np.array([r['awards'] for r in rows])
    failed = ~a[:,1,0]
    hit = a.all(2)&failed[:,None]
    initial = np.array([r['game']<12 for r in rows])
    any_stable = hit[:,2:].any(1)
    upper = int(hit[:,4:].any(1).sum())
    halves = [int(any_stable[f].sum()) for f in (initial,~initial)]
    for k,role in enumerate(ROLES):
        result[role].update(stable_saves=int(hit[:,k].sum()),saved=int((a[:,k,0]&failed).sum()),
                            displaced=int((~a[:,k,0]&~failed).sum()))
    return dict(result=result,halves=halves,upper=upper,
                passed=sum(halves)>=5 and min(halves)>0 and upper>=3)


def report():
    path = DATA/'results.json'
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    def pins(files):
        return proof.audit.pins(files|{path,Path(proof.__file__),Path(__file__)})
    def evidence(model):
        model.train = {r['id'] for r in job.bridge.load(set())}
        return diagnostic(d['rows'])
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,
                        measures=measures,forecast=evidence):
        proof.report()


if __name__=='__main__':
    report()
