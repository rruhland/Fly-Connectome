"""Recover pre-impact motion in the TT2133 delayed practice histories."""
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2135_delayed_transfer as F
from .tt4_transfer_trial import _hash,_read,_write

A,P,R,H,L,T,K,D,W = F.A,F.P,F.R,F.H,F.L,F.T,F.K,F.D,F.W
V = D.P.V
COMPILE = V.compiled.__wrapped__
ROOT = Path('artifacts/tt2160_deep_contact')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    files = [Path(m.__file__) for m in (P,R,V,V.J,V.C,V.C.B,V.C.L.F,T,D)]
    files += [Path(__file__),V.C.L.F.CPP,P.PLAN,P.ROOT/'summary.json',K.DATA,F.PLAN,F.ROOT/'original.npz']
    _write(PLAN,dict(pins={**_read(P.PLAN)['pins'],**W.T.G.B.A.pins(files)},
        method='Reissue all 49 delayed TT2133 practices with the same perturbations. '
        'Record ball position and velocity before integration, aligned blade '
        'position, normal and surface velocity at the projected contact on '
        'the face. Reuse the first trace row, otherwise unused by the teacher. '
        'Require every teacher choice, legal count per round, final exit and '
        'perturbation count to match TT2133. Keep the 31 training cases isolated '
        'from the 12 plus six historical held cases for future motor learning. '
        'Native approach labels are diagnosis and training only.'))


@lru_cache(maxsize=2)
def instrument(latch):
    base = V.C.B.inject
    def inject(src):
        code = base(src)
        before = 'mj_step(model, d);'
        marker = 'approach[18] = hit ? 1. : 0.;'
        assert code.count(before)==code.count(marker)==1
        code = code.replace(before,'''
                    double initial[6];
                    std::copy_n(d->qpos + pos, 3, initial);
                    std::copy_n(d->qvel + vel, 3, initial+3);
                    '''+before)
        # geom_xpos, geom_xmat and cvel are the quantities at collision detection.
        return code.replace(marker,marker+'''
                            if (traces) {
                                double* sample = traces + static_cast<size_t>(i) * frames * 17;
                                std::copy_n(initial,6,sample);
                                double twist[6], offset[3], rot[3];
                                mj_objectVelocity(model,d,mjOBJ_GEOM,blade,twist,0);
                                mju_sub3(offset,initial,center);
                                const double* normal = approach+7;
                                const double height = mju_dot3(offset,normal);
                                mju_addToScl3(offset,normal,std::copysign(.006,height)-height);
                                mju_cross(rot,twist,offset);
                                mju_add3(sample+6,twist+3,rot);
                                std::copy_n(twist,6,sample+9);
                            }''')
    with patch.object(V.C.B,'inject',inject):
        if latch:
            return COMPILE(True)
        return V.J.compiled.__wrapped__()


def trial(a,sim,c,latch,moves):
    with patch.object(V,'compiled',instrument):
        s,tr = R.trial(a,sim,c,latch,moves)
    return s,tr[:,0,:15].copy()


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    rows = _read(P.ROOT/'summary.json')['rows']
    data = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,len(rows),4):
            r,p,w,c,latch = (train+test)[i]
            assert r['prefix']==rows[i]['prefix']
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            obs = []
            def score(z):
                moves = P.motion(t,m.limits,q,eta,z,A.J)
                s,motion = trial(a,sim,c,latch,moves)
                obs.append(dict(z=z,motion=motion,legal=s['legal'],approach=s['approach'],
                               exit=s['exit'],landing=s['landing']))
                return s
            result = T.practice(score,*P.innovations(i))
            assert result==rows[i]['late']
            data.append(dict(i=i,q=q,eta=eta,**{k:np.concatenate([d[k] for d in obs]) for k in obs[0]}))
            print(i,result['paid'],flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([d[k] for d in data]) for k in data[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def load():
    parts = []
    for j in range(4):
        f = ROOT/f'part-{j}.npz'
        assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
        with np.load(f) as d:
            parts.append(dict(d))
    ids = np.argsort(np.concatenate([d['i'] for d in parts]))
    data = {k:np.concatenate([d[k] for d in parts])[ids] for k in parts[0]}
    np.testing.assert_array_equal(data['i'],np.arange(49))
    assert data['legal'].shape==(49,113)
    return data


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
