"""Test outward base speed at contact on both wings without changing the intended total turn."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt1430_mixed_cuts as D, tt1282_fast_consensus as X, tt1065_rotary_transfer as R
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1431_base_momentum')
PLAN = ROOT/'protocol.json'
P = D.P
ROLES = ['prior','delayed','advanced','extra']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (D,X,X.U,R,P.E)]
    files += [Path(__file__),D.PLAN,D.DATA,D.ROOT/'summary.json',R.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='In TT1430 wing histories the failing strokes already turn '
        'outward more strongly. Test timing rather than increasing total turn. '
        'At +6 estimate arrival from current image. A short inward then outward '
        'command change shifts the base sweep later. Test reverse and outward-only '
        'as controls. Same rule on both sides. Use TT1106 with live encoder and '
        'reference feedback through the finish. Rate clipping may change net turn. '
        'Measure common pre-touch blade velocity, ball exit and legal returns. '
        'Controls only at +6 through +11. All 31 original approaches, historical '
        'image stream. No qualifications.',
        gate='Require delayed to improve median forward blade and ball speed and '
        'gain at least three net awards without degrading either wing, better than '
        'reverse and extra. Report physical headroom and losses.'))


def shift(onset,x):
    delta = np.zeros((len(ROLES),6,5))
    family = D.B.family(onset)
    if family=='other' or x is None or x[4]>=-.85:
        return delta
    h = int(np.clip(np.rint(60*(-1.50-x[1])/x[4]),5,8))
    j = h-4
    d = .30 if family=='left' else -.30
    delta[1,j-2:j,0] = -d
    delta[1,j:j+2,0] = d
    delta[2] = -delta[1]
    delta[3,j:j+2,0] = d
    return delta


def compare(m,arm,sim,r,c,latch):
    w,tape,mem = X.initial(dict(r,j=r['point'],k=r['leg']))
    changes = shift(r['onset'],w['ticks'][6]['x'])
    args = (m.actor.gain,*c.args[1:])
    def trial(drives):
        result = []
        measure = X.U.P.T.measure
        def observed(*args):
            z = measure(*args)
            result.append(z)
            return z
        d,n = zip(*drives,strict=True)
        with patch.object(X.U.P.T,'measure',observed):
            y,t = X.U.trial(sim,args,np.array(d),np.array(n),changes,latch)
        return y,t,result[0]
    base = X.raw(m,mem,w,tape,'prior')
    fixed,trace,_ = trial([base]*len(changes))
    refreshed = [X.raw(m,mem,w,tape,'prior',v) for v in trace]
    y,actual,z = trial(refreshed)
    assert y[0]==fixed[0]==r['paid']
    np.testing.assert_allclose(actual[:,:5,6:11],trace[:,:5,6:11],atol=1.e-8,rtol=0.)
    hit = z['approach'][:,18]>0
    v = z['exit'][:,2:5]
    if r['touched']:
        np.testing.assert_allclose(v[0],r['checks'][2]['exit'],atol=1.e-7,rtol=0.)
    j = int(np.ceil(60*min(z['approach'][:,0]) - 1.e-7))-1
    blade = None
    if all(hit) and j>=1:
        pose = arm.pose(actual[:,j-1:j+1,6:11].reshape(-1,5)).reshape(-1,2,6)
        vel = 60*(pose[:,1,:3]-pose[:,0,:3])
        blade = vel[:,1].tolist()
    return dict(prefix=r['prefix'],family=r['family'],launch=r['launch'],legal=y.tolist(),
        hit=hit.tolist(),velocity=v.tolist(),tick=j,forward=blade,
        sum_pan=z['rates'][:,:6,0].sum(1).tolist())


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    matched = [r for r in rows if r['forward']]
    v = np.array([r['forward'] for r in matched])
    ball = np.array([r['velocity'] for r in matched])[:,:,1]
    return dict(count=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
        lost=(~y&y[:,:1]).sum(0).tolist(),possible=int(y.any(1).sum()),pairs=len(v),
        blade=np.median(v-v[:,:1],0).tolist(),ball=np.median(ball-ball[:,:1],0).tolist())


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,arm = P.T.motor('prior'),R.Arm()
    sim = P.cache._env(a).engine.predict
    start = process_time()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m,6):
            if r['family']=='other':
                continue
            c.restore(a)
            rows.append(compare(m,arm,sim,r,c,latch))
    results = {k:stats([r for r in rows if k=='both' or r['family']==k])
               for k in ('both','left','right')}
    t = results['both']
    a,b,c,d = t['legal']
    passed = (b>=a+3 and b>max(c,d) and t['blade'][1]>0 and t['ball'][1]>0 and
              all(v['legal'][1]>=v['legal'][0] for v in results.values()))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=results,passed=passed,
                                    cpu=process_time()-start))
    print(results,passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
