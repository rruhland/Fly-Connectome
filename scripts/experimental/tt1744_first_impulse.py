"""Compare the same four-control joint impulse at onset and six controls later."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1741_servo_practice as S
from .tt4_transfer_trial import _read,_write,_hash

R,T,P,D = S.R,S.T,S.P,S.D
ROOT = Path('artifacts/tt1744_first_impulse')
PLAN = ROOT/'protocol.json'
SOURCES = [D,T.T.C.S.B,T.T.Q,R.Z]
DATA = ROOT/'effects.npz'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (S,R,R.X,R.U,T,D)]
    files += [Path(__file__),S.DATA,S.PLAN,S.ROOT/'summary.json',R.PLAN]
    for v in SOURCES:
        files.extend([v.DATA,v.PLAN,v.ROOT/'summary.json'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='At the first public swing packet or six controls later add the '
        'same four-control signed rate increment of +/-0.32 on one of five '
        'joints. Mirror pan and roll. Test each at onset or delayed. Measure '
        'physical effects on the +6 encoder, outgoing speed and touch and legal '
        'changes, with servo and refreshed tenth control. All fast wings in '
        'TT1430, TT1607, TT1654 and TT1706. Fixed optical readout from historical '
        'stroke and no credit from future outcomes. Compare on especially wide '
        'abs(projected x)>=.30 at onset and all others. Validate elbow release '
        'issued from the onset cut against TT1741 at +6. No game claim.',
        gate='Require identical awards for the incumbent and TT1741 release, '
        'and at least four additional wide faults solvable early over late. '
        'If early alone is insufficient, count union and stage dependence.'))


def edits(x):
    sign = 1 if D.B.family(x)=='left' else -1
    pair = np.diag([sign,1.,1.,1.,sign])*.32
    z = np.zeros((22,32,5))
    z[1,6:] = T.pulses(x)[4,:26]
    z[2:12,:4] = np.vstack([pair,-pair])[:,None,:]
    z[12:22,6:10] = z[2:12,:4]
    return z


def evaluate(a,sim,m,item,changes):
    r,pt,w,c,l = item
    mem,tape,_ = R.setup(m,r,pt,w)
    with patch.object(R.U,'Y',P.T):
        base = R.U.raw(m,mem,w,tape)
        _,h = R.trial(a,sim,m,c,l,[base]*len(changes),changes)
        raw = [R.U.raw(m,mem,w,tape,v) for v in h]
    z,actual = R.trial(a,sim,m,c,l,raw,changes)
    np.testing.assert_allclose(h[:,:11,6:11],actual[:,:11,6:11],atol=1.e-7,rtol=0.)
    return z,actual


def summarize(y,delta):
    def grade(i):
        hits = y[:,i].any(1)&~y[:,0]
        return dict(cover=int(hits.sum()),wins=y[:,i].sum(0).tolist(),
            lost=(y[:,:1]&~y[:,i]).sum(0).tolist(),
            saves=(~y[:,:1]&y[:,i]).sum(0).tolist())
    return dict(n=len(y),paid=int(sum(y[:,0])),union=int(sum(~y[:,0]&y[:,2:].any(1))),
        early=grade(slice(2,12)),late=grade(slice(12,22)),spread=np.median(delta,axis=0).tolist())


def report(rows,d):
    y,h = d['legal'],d['q6']
    delta = abs(np.diagonal(h[:,2:7]-h[:,7:12],axis1=1,axis2=2))
    wide = np.array([r['wide'] for r in rows])
    z = {name:summarize(y[idx],delta[idx]) for name,idx in
         [('all',np.ones(len(y),bool)),('wide',wide),('inner',~wide)]}
    return dict(stats=z,passed=z['wide']['early']['cover']>=z['wide']['late']['cover']+4)


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    with np.load(S.DATA) as d:
        ref = {r['prefix']:y for r,y in zip(_read(S.ROOT/'summary.json')['rows'],d['legal'])}
    rows,data = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for source in SOURCES:
            for item in source.load(m,0):
                r,pt,w,c,l = item
                x = w['ticks'][0]['x']
                if D.B.family(x)=='other':
                    continue
                z,h = evaluate(a,sim,m,item,edits(x))
                np.testing.assert_array_equal(z['legal'][:2],ref[r['prefix']][[0,4]])
                width = abs(x[0]+x[3]*(-1.53-x[1])/x[4])
                rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],panel=r['panel'],
                   width=width,wide=width>=.30,side=D.B.family(x)))
                data.append(dict(legal=z['legal'],hit=z['approach'][:,18]>0,
                                 exit=z['exit'][:,2:5],q6=h[:,6,6:11]))
                if len(rows)%10==0:
                    print(len(rows),round(process_time()-start,1),flush=True)
    d = {k:np.array([v[k] for v in data]) for k in data[0]}
    np.savez_compressed(DATA,**d)
    s = report(rows,d)
    _write(ROOT/'summary.json',dict(rows=rows,protocol=_hash(PLAN),data=_hash(DATA),
                                     cpu=process_time()-start,**s))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
