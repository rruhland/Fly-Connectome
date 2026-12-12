"""Measure actual motor force limits during a matched late command intervention."""
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import tt1430_mixed_cuts as D, tt1431_base_momentum as B
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1433_actuator_response')
P = D.P
PLAN = ROOT/'protocol.json'

# For diagnostic replay only, use the first five trace columns to count
# substeps at either current actuator force limit after the ordinary step.
OBSERVE = """
                    if (traces) {
                        double* limits = traces + (static_cast<size_t>(i)*frames + t)*17;
                        for (int j=0;j<5;j++){
                            if(!tick) limits[j]=0.;
                            const int a = active[j];
                            double force = d->actuator_force[a];
                            if (model->actuator_forcelimited[a] &&
                                (force >= model->actuator_forcerange[2*a+1]-1.e-8 ||
                                 force <= model->actuator_forcerange[2*a]+1.e-8))
                                limits[j]+=1./micro;
                        }
                    }
"""


@lru_cache(maxsize=2)
def instrumented(latch):
    inject = P.V.C.B.inject
    def record(src):
        code = inject(src)
        assert code.count('mj_step(model, d);')==1
        return code.replace('mj_step(model, d);','mj_step(model, d);'+OBSERVE)
    with patch.object(P.V.C.B,'inject',record):
        return P.V.compiled.__wrapped__(True) if latch else P.V.J.compiled.__wrapped__()


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(D.__file__),Path(P.V.__file__),Path(P.E.__file__),
             P.V.C.L.F.CPP,D.PLAN,D.DATA,D.ROOT/'summary.json',B.PLAN,B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On all TT1430 touched approaches, count native actuator force '
        'saturation per substep. Test a one-control signed 0.3 pan increment '
        'three full controls before the last completed precontact tick. Keep '
        'other signed commands fixed. Measure resulting joint and blade response '
        'at the common endpoint. Uses future contact time for diagnosis only. '
        'Separate wings and other, wins and losses. Expect at least 50% median '
        'pan saturation in last four intervals of failed wings and lower '
        'response than non-wing controls. Retain all empty and clipped records.'))


def trial(a,m,sim,arm,r,pt,w,c,latch):
    h = pt['placements']['delivered'][r['leg']]['near_contact']
    if not h:
        return None
    t = w['t']
    j = h['step']-t-1
    assert 4<=j<32
    d = np.tile(D.tape(pt,t)[None],(3,1,1))
    d[1:,j-3,0] = np.clip(d[0,j-3,0]+np.array([.3,-.3]),-.8,.8)
    trace = np.full((3,120,17),np.nan)
    call = sim.trajectories
    c.restore(a)
    with (patch.object(P.V.C,'compiled',lambda:instrumented(latch)),
          patch.object(sim,'trajectories',lambda *args,**kw:call(*args,traces=trace,**kw))):
        z = P.E.measure(sim,c.args,d)
    assert z['legal'][0]==r['paid']
    np.testing.assert_allclose(z['exit'][0,2:5],r['checks'][1]['exit'],rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(trace[0,j,6:11],w['ticks'][j]['q'][:5],rtol=0.,atol=1.e-8)
    f = trace[0,j-4:j,:5]
    assert np.isfinite(f).all() and np.min(f)>=0. and np.max(f)<=1.
    poses = arm.pose(trace[:,j-1:j+1,6:11].reshape(-1,5)).reshape(3,2,6)
    v = 60*(poses[:,1,:3]-poses[:,0,:3])
    return dict(prefix=r['prefix'],family=r['family'],paid=r['paid'],tick=j,
        saturation=f.mean(0).tolist(),command=d[:,j-3,0].tolist(),
        target=float(trace[1,j-1,11]-trace[2,j-1,11]),
        achieved=float(trace[1,j,6]-trace[2,j,6]),
        velocity=float(np.linalg.norm(v[1]-v[2])),
        prior_gap=float(abs(trace[0,j-1,11]-trace[0,j,6])),
        before=bool(np.any(z['approach'][1:,0]*60<=j)))


def stats(rows):
    return dict(n=len(rows),before=sum(r['before'] for r in rows),
        **{k:np.median([r[k] for r in rows],axis=0).tolist()
           for k in ('saturation','target','achieved','velocity','prior_gap')})


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,arm = P.T.motor('prior'),B.R.Arm()
    sim = P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m):
            if r['touched']:
                rows.append(trial(a,m,sim,arm,r,pt,w,c,latch))
    groups = {g+'_'+s:stats([r for r in rows if (r['family']=='other')==(g=='other')
              and r['paid']==(s=='paid')]) for g in ('wing','other') for s in ('paid','fault')}
    print(groups)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=groups))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
