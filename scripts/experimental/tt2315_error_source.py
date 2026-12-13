"""Do practice gains come from grading touches or grading complete misses?"""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2314_failure_information as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2315_error_source')
PLAN = ROOT/'protocol.json'
MODES = ['contact','distance','both','binary']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(F.__file__),F.PLAN,F.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(F.PLAN)['pins'],**_read(F.ROOT/'summary.json')['pins'],
        **F.S.W.T.G.B.A.pins(files)},modes=MODES,method='Same 63 earlier lessons, '
        'same complementary start and innovations as TT2314. Hold legal grading '
        'fixed and always favor an unsuccessful touch over an outright miss. '
        'Vary independently the ranking among failed contacts by TT1550 cost '
        'and the ranking among complete misses by TT1550 cost. Stable ties. '
        'Reproduce binary and compare with original unconstrained grading. '
        'Teacher attribution only. No public observation claim.',
        gate='Pursue a single channel if no more than one solve behind both and '
        'at least two solves ahead of binary in each group.'))


def replay(mode,group,i,z,noise,order,measure):
    raw = []
    def evaluate(v):
        obs = measure(v)
        raw.append(obs)
        win,cost,hit = obs.T
        rank = .5+np.arctan(cost)/np.pi
        touch = rank if mode in ('both','contact') else 0.
        miss = rank if mode in ('both','distance') else 0.
        alt = np.where(hit,touch,1.+miss)
        return np.stack([win,np.where(win,cost,alt)],1)
    start = F.Q.initial('coverage',z,order,noise[0])
    moves,result,chosen = F.Q.practice(start,noise,evaluate)
    return dict(moves=moves,result=result,chosen=chosen,raw=np.vstack(raw))


def run(slot):
    with patch.multiple(F,PLAN=PLAN,ROOT=ROOT,MODES=MODES,replay=replay):
        F.run(slot)


def report():
    _,bank,order = F.Q.load()
    files = [Path(__file__),PLAN]
    outcomes = []
    for slot in range(3):
        f = ROOT/f'part-{slot}.npz'
        files.extend([f,f.with_suffix('.json'),F.ROOT/f.name,F.U.ROOT/f.name])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as d,np.load(F.ROOT/f.name) as control:
            np.testing.assert_array_equal(d['prefix'],control['prefix'])
            np.testing.assert_array_equal(d['k'],np.arange(slot,63,3))
            np.testing.assert_allclose(d['moves'][:,3],control['moves'][:,1],atol=1.e-11)
            np.testing.assert_allclose(d['raw'][:,3],control['raw'][:,1],atol=1.e-10)
            for t,k0 in enumerate(d['k']):
                k = int(k0)
                group = int(k>=20)
                i = k-20 if group else k+F.S.N
                noise = F.U.innovations(i) if group else F.Q.innovations(i)
                if group:
                    # The partition index uses global k, hence an offset of 20.
                    with np.load(F.U.ROOT/f'part-{i%3}.npz') as source:
                        assert source['prefix'][i//3]==d['prefix'][t]
                        z = F.U.actions(source['key'][i//3])
                else:
                    z = bank[i]
                for j,mode in enumerate(MODES):
                    stream = iter(d['raw'][t,j].reshape(4,6,3))
                    rec = replay(mode,group,i,z,noise,order['coverage'],lambda _:next(stream))
                    for n,b in rec.items():
                        np.testing.assert_allclose(b,d[n][t,j],atol=1.e-11)
                wins = d['raw'][t,:,:,0].astype(bool)
                outcomes.append((k,np.vstack([wins,control['raw'][t,0,:,0].astype(bool)])))
    y = np.stack([v for k,v in sorted(outcomes)])
    out = {}
    for group,w in [('rapid',y[:20]),('drill',y[20:])]:
        out[group] = {name:[int(w[:,j,:k].any(1).sum()) for k in (6,12,18,24)]
                      for j,name in enumerate(MODES+['original'])}
    credit = {name:all(v[name][-1]>=max(v['both'][-1]-1,v['binary'][-1]+2) for v in out.values())
              for name in MODES[:2]}
    return dict(pins=F.S.W.T.G.B.A.pins(files),groups=out,credit=credit)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['groups'],s['credit'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
