"""Determine the spatial accuracy needed by successful native deep strokes."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2161_face_audit as B
from .tt4_transfer_trial import _hash,_read,_write

C = B.C
H,P,V,L,W = C.H,C.P,C.V,C.L,C.W
ROOT = Path('artifacts/tt2213_contact_tolerance')
PLAN = ROOT/'protocol.json'
DIST = [2,5,10,20]
TIMES = [0,4,6]


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(C.__file__),Path(B.__file__),Path(H.__file__),H.DATA,C.PLAN,
             B.ROOT/'summary.json',C.P.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(C.PLAN)['pins'],**W.T.G.B.A.pins(paths)},dist=DIST,times=TIMES,
        method='Fixed TT2133 delayed teacher commands for all 49 shots. Apply '
        'one diagnostic translation after actual table separation at z>=.84 '
        'on ascent. Verify unshifted reissues. Measure whether both signs '
        'of 2, 5, 10 and 20 mm shifts retain legal returns on each axis. '
        'Also shift by both signs of the calibrated TT2130 crossing position '
        'and timing residual converted to space at the reference velocity. '
        'This is a synthetic local sensitivity diagnostic. No shifted '
        'trajectory counts as a real arm award or as a new training example.',
        gate='Treat localization as material if paired survival on the 18 '
        'held approaches with selected wins is below half at tick six.'))


def translations():
    with np.load(H.DATA) as f:
        y,x = f['labels'],f['packets']
    axis = np.array([np.eye(3)[j]*s*d/1000 for d in DIST for j in range(3) for s in (-1,1)])
    tests = [np.zeros((len(y),1,3)),np.tile(axis,(len(y),1,1))]
    for t in TIMES:
        a = np.stack([H.estimate(v,t) for v in x[:,H.OFFSETS.index(t)]])
        if not t:
            first = a
        delta = H.correct(first,a,y[:,:6])[:,:3]-y[:,:3]
        shift = delta[:,[0,0,1]]*[1.,0.,1.]-y[:,3:6]*delta[:,2:3]/60
        tests.append(np.stack([-shift,shift],axis=1))
    z = np.concatenate(tests,axis=1)
    assert np.max(abs(z[:,:,2]))<.05
    return z


@lru_cache(maxsize=2)
def instrument(latch):
    base = V.C.B.inject
    def inject(src):
        code = base(src)
        marker = 'const double* velocity = d->qvel + vel;'
        start = 'double best_approach ='
        assert code.count(marker)==code.count(start)==1
        return code.replace(start,'bool moved = false; '+start).replace(marker,marker+'''
                    if (!moved && bounced && !struck && d->qpos[pos+2] >= .84 && velocity[2]>0.) {
                        double* record = traces + (static_cast<size_t>(i)*frames+frames-1)*17;
                        for (int j = 0; j < 3; ++j) d->qpos[pos+j] += record[j];
                        record[3] = d->time-start;
                        record[4] = d->qpos[pos+2];
                        moved = true;
                    }''')
    with patch.object(V.C.B,'inject',inject):
        return C.COMPILE(True) if latch else V.J.compiled.__wrapped__()


def probe(a,sim,c,latch,moves,shift):
    trial = sim.trajectories
    trace = np.full((len(moves),120,17),np.nan)
    trace[:,-1,:3] = shift
    def observe(*args,**kwargs):
        return trial(*args,traces=trace,**kwargs)
    with patch.object(V,'compiled',instrument),patch.object(sim,'trajectories',observe):
        s = C.D.score(a,sim,c,latch,moves)
    np.testing.assert_array_equal(trace[:,-1,:3],shift)
    mark = trace[:,-1,3:5]
    assert np.isfinite(mark).all() and np.all(mark[:,1]>.78)
    assert np.ptp(mark[:,0])==0. and np.all(mark[:,0]<s['approach'][:,0])
    return s,mark


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    shift = translations()
    old = C.load()
    a,m,sim = L.setup(slot)
    train,test = C.R.B.packets(m)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            moves = P.motion(t,m.limits,old['q'][i],old['eta'][i],old['z'][i,96],C.A.J)
            s,mark = probe(a,sim,c,latch,np.repeat(moves,len(shift[i]),axis=0),shift[i])
            for k in ('legal','exit','approach'):
                np.testing.assert_allclose(s[k][0],old[k][i,96],atol=1.e-10)
            rows.append(dict(i=i,legal=s['legal'],exit=s['exit'],mark=mark,shift=shift[i]))
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(path.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(path)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
