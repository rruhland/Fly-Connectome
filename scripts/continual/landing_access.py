"""CL1694. Remaining pan and roll leverage at two late decision points."""
import gzip
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import response_trial as trial, branch_rates as fit
from .branch_rates import timing,law,run,ref,src,motor,fork

ROOT = Path('artifacts/cl1694_landing_access')
EDITS = np.array([(0,0)]+[p for p in product(range(-24,25,8),repeat=2) if any(p)])


def steer(tape,start,stop):
    u = np.repeat(tape[None],len(EDITS),axis=0)
    if start<stop:
        assert start>0
        for j in range(start,stop):
            for i,k in enumerate((0,4)):
                target = tape[j,k]+np.clip(EDITS[:,i],-4*(j-start+1),4*(j-start+1))
                last = u[:,j-1,k]
                u[:,j,k] = np.clip(np.clip(target,-34,34),last-8,last+8)
        u[:,stop:,[0,4]] = u[:,stop-1:stop,[0,4]]
    np.testing.assert_array_equal(u[0],tape)
    assert abs(u).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    return u


def outcomes(sim,e,a,z):
    p = np.array(e['params'])
    settings = law.calibration('constant',p[109],2.,0.)
    deadline = (p[107]+e['stop'])/30
    u = steer(np.array(e['tape']),a,e['stop'])
    def grade(h):
        return run.fit.prev.count(h,deadline)
    h = sim(p,u,settings)
    np.testing.assert_allclose(h[0,h[0,:,3]>0,:5],np.array(e['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
    n = grade(h)
    floor = np.minimum(n,np.minimum(*[grade(sim(timing.desynchronize(p,k),u,settings)) for k in (-6,6)]))
    unique = np.sort(np.unique(u.reshape(len(u),-1),axis=0,return_index=True)[1])
    def summarize(idx):
        return dict(n=len(idx),best=int(n[idx].max()),robust=int(floor[idx].max()),
                    pairs=int((floor[idx]>=2).sum()),triples=int((floor[idx]>=3).sum()))
    q = p.copy()
    q[118:120] = 0.
    q[138:141] = 0.
    ordinary = int(grade(sim(q,u[:1],settings))[0])
    k = 1+int(n[0])
    c = h[0,k]
    why = ('outside' if c[2]>.076 else 'absent' if not c[3] else 'expiry'
           if c[3]>=deadline else 'speed' if c[0]<=.05 else 'height')
    result = dict(seed=e['seed'],level=z['level'],start=a,stop=e['stop'],hits=int(n[0]),
             low=int(floor[0]),zero=ordinary,reason=why,miss=c[:5].tolist(),
             both=summarize(unique),pan=summarize(unique[EDITS[unique,1]==0]),
             roll=summarize(unique[EDITS[unique,0]==0]),scores=n.tolist(),floor=floor.tolist(),
             unique=unique.tolist())
    return result


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'PROTOCOL.md',trial.ROOT/'ACTIVE.md',
             fork.CONTACT,timing.sim.CPP,timing.sim.FIT,timing.sim.CPP.with_suffix('.cjs'),
             *(Path(m.__file__) for m in (trial,trial.active,timing,timing.ref,timing.sim,law,motor,fork))]
    rows = dict(revision=[],later=[])
    with (fit.runtime() as (_,sim),patch.object(timing,'play',trial)):
        for g in range(4):
            f = trial.path(g,'signed')
            files.extend([f,trial.ROOT/f'cost-signed-{g}.json'])
            records = json.loads(gzip.decompress(f.read_bytes()))[:-1]
            for e,z in zip(timing.capture(g,'signed'),records,strict=True):
                assert e['seed']==z['seed']
                trace = z['trace'][16:e['stop']+16]
                at = next((j for j,t in enumerate(trace) if t['choice'] and
                           t['effect']['n']==1 and t['effect']['request'] and
                           t['effect']['ratio'] is not None),len(trace))
                late = next((j for j,t in enumerate(trace) if j>=at and
                             t['choice']['originalH']<=-4),len(trace))
                for k,i in zip(rows,(at,late),strict=True):
                    rows[k].append(outcomes(sim,e,i,z))
    for k,d in rows.items():
        assert len(d)==24 and sum(r['hits'] for r in d)==28
        for level in (0,1):
            b = [r for r in d if (r['level']>.7)==level]
            print(k,level,[(key,sum(r[key] for r in b)) for key in ('hits','low','zero')],
                  [[sum(r[m][j] for r in b) for j in ('best','robust')] for m in ('pan','roll','both')])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,edits=EDITS.tolist(),pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
