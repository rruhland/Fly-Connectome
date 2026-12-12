"""Fit sensor-based neutral motor commands, then measure the effect of equal-span probes."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt1430_mixed_cuts as D, tt1380_motor_history as M
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1438_effort_probe')
PLAN = ROOT/'protocol.json'
P = D.P
ROLES = ['ordinary','zero','learned','rails']
AMPLITUDE = np.array([.30,.30,.30,.80])


def fit(samples):
    # Least squares for sign of acceleration as a function of measured
    # movement, reference error and the next reference increment.
    s,t = np.vstack([v[:-1] for v in samples]),np.vstack([v[1:] for v in samples])
    z = np.stack([np.ones_like(s[:,:5]),s[:,5:10],s[:,10:15],t[:,15:20]],axis=2)
    sign = np.sign(t[:,5:10]-s[:,5:10])
    w = np.array([np.linalg.lstsq(a,b,rcond=None)[0] for a,b in zip(z.transpose(1,0,2),sign.T)])
    assert np.all(w[:,3]>0.)
    return -w[:,:3]/w[:,3:]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(M.__file__),Path(D.__file__),D.PLAN,D.DATA,
             D.ROOT/'summary.json',M.PLAN,ROOT.parent/'tt1433_actuator_response/summary.json']
    cfg = _read(M.PLAN)
    ids = {r['launch'] for r in _read(D.ROOT/'summary.json')['rows']}
    train = [r for r in cfg['train'] if r['launch'] not in ids]
    files.extend(Path(r['source']) for r in train)
    samples = M.training(dict(train=train))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='At control eight use current public reference lag and last motion '
        'to read a command predicted to give zero acceleration by a local linear '
        'sign fit from earlier motor transitions. Change one joint for one control '
        'and retain other signed commands. Compare equal 0.60 command spans around '
        'ordinary, zero and learned centers, clipping each center to +/-0.50. '
        'Full rails as separate headroom. Keep later original signed commands '
        'fixed to isolate the motor. Measure absolute separation of the probed '
        'joint angle two controls later, before the original contacts. Verify '
        'baseline legal. The union of physical wins is diagnostic only. '
        'No deployment or alternative-action access in a player.',
        gate='Seek at least 25% fewer unresponsive probes (<0.1 mrad) than both '
        'ordinary and zero with higher median response. Compare opportunities '
        'for legal returns independently. Stop if no additional leverage.',
        fit=fit(samples).tolist(),samples=len(samples),transitions=sum(len(v)-1 for v in samples),
        launches=sorted({r['launch'] for r in train}),roles=ROLES))


def commands(w,tape,stride,coef):
    q = np.array(w['ticks'][8]['q'][:5])
    v = q-w['ticks'][7]['q'][:5]
    gap = w['ticks'][8]['ref'][:5]-q
    u = (coef[:,0]+coef[:,1]*v+coef[:,2]*gap)/stride[:5]
    centers = np.clip([tape[2],np.zeros(5),u,np.zeros(5)],-.50,.50)
    y = np.tile(tape[None],(1+2*5*len(ROLES),1,1))
    for j in range(5):
        y[1+2*j::10,2,j] = centers[:,j]-AMPLITUDE
        y[2+2*j::10,2,j] = centers[:,j]+AMPLITUDE
    return y


def trial(a,sim,r,pt,w,c,latch,coef):
    d = commands(w,D.tape(pt,w['t']+6),c.args[-1],coef)
    trace = np.full((len(d),120,17),np.nan)
    call = sim.trajectories
    with patch.object(sim,'trajectories',lambda *args,**kw:call(*args,traces=trace,**kw)):
        z = D.score(a,sim,c,latch,d)
    assert z['legal'][0]==r['paid']
    np.testing.assert_allclose(trace[0,2,6:11],w['ticks'][8]['q'][:5],atol=1.e-8,rtol=0.)
    poses = trace[1:,4,6:11].reshape(-1,5,2,5)
    delta = abs(np.diagonal(poses[:,:,1]-poses[:,:,0],axis1=1,axis2=2))
    assert np.isfinite(delta).all()
    prior_hit = z['approach'][:,18]>0
    early = prior_hit & (60*z['approach'][:,0]<4.)
    return dict(prefix=r['prefix'],prior=r['paid'],family=r['family'],launch=r['launch'],
                early=int(early.sum()),delta=delta.tolist(),legal=z['legal'][1:].reshape(-1,5,2).tolist())


def stats(rows):
    d = np.array([r['delta'] for r in rows])
    y = np.array([r['legal'] for r in rows])
    failed = np.array([not r['prior'] for r in rows])
    return dict(n=len(rows),early=sum(r['early'] for r in rows),
        unresponsive=(d<.0001).sum((0,2)).tolist(),median_mrad=(1000*np.median(d,(0,2))).tolist(),
        dead_by_joint=(d<.0001).sum(0).tolist(),possible=y[failed].any((2,3)).sum(0).tolist(),
        paid_attempts=y[failed].sum((0,2,3)).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        rows = [trial(a,sim,r,pt,w,c,latch,np.array(p['fit'])) for r,pt,w,c,latch in D.load(m,6)
                if r['family']!='other']
    s = stats(rows)
    d,y = s['unresponsive'],s['median_mrad']
    ok = d[2]<=.75*min(d[:2]) and y[2]>max(y[:2]) and s['early']==0
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,rows=rows,passed=ok,
                                  cpu=process_time()-start))
    print(s,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
