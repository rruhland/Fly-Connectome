"""Practice around a measured vulnerability to vertical localization errors."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2214_tolerance_audit as A, tt2162_face_teacher as F
from .tt4_transfer_trial import _hash,_read,_write

U = A.U
C,P,L,W = U.C,U.P,U.L,U.W
ROOT = Path('artifacts/tt2215_vertical_practice')
PLAN = ROOT/'protocol.json'
FIT = [0,-5,5]
TEST = [0,-2,2,-5,5,-8,8,-10,10]


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (U,A,F,C,P,C.T.C.F.B)]
    paths += [Path(__file__),A.ROOT/'summary.json',U.PLAN,F.PLAN,F.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(U.PLAN)['pins'],**W.T.G.B.A.pins(paths)},fit=FIT,test=TEST,
        method='Teacher study. Keep TT2133 preparation and four matched '
        '24-proposal rounds. Score each proposal under three diagnostic '
        'height offsets in mm. Prefer the highest number of wins with '
        'nominal as tie breaker, then mean bounded cost across offsets. '
        'Compare selected movements with TT2133 nominal and TT2162 '
        'face-directed controls at identical verification offsets. '
        'Three times the rollouts per proposal during optimization. No '
        'evaluation gain or physical arm credit from shifted trials.',
        gate='Continue only if at least ten of 49 retain the award at every '
        'tested height through 5 mm and six through 8 mm. Require >=30 '
        'nominal successes and compare controls for context.'))


def fit_score(s):
    paid = s['legal'].reshape(-1,3).astype(float)
    cost = C.T.C.F.B.cost(s).reshape(-1,3)
    bounded = np.where(paid,cost+20,cost)
    return 5*paid.sum(1)+2*paid[:,0]-np.clip(bounded,0,10).mean(1)/10.


def practice(a,m,sim,row,i,old,face):
    r,p,w,c,latch = row
    t = w['ticks'][0]
    def test(z,scales):
        moves = P.motion(t,m.limits,old['q'][i],old['eta'][i],z,C.A.J)
        shift = np.zeros((len(z)*len(scales),3))
        shift[:,2] = np.tile(scales,len(z))/1000
        return U.probe(a,sim,c,latch,np.repeat(moves,len(scales),axis=0),shift)[0]
    noise,_ = P.innovations(i)
    avg,cov = np.zeros(10),np.eye(10)
    history = []
    for j,n in enumerate(noise):
        z = avg+n@np.linalg.cholesky(cov).T
        if j:
            z[:5] = elite
        else:
            z[0] = 0.
        s = test(z,FIT)
        if not j:
            for k in ('legal','exit','approach'):
                np.testing.assert_allclose(s[k][::3],old[k][i,:24],atol=1.e-9)
        metric = fit_score(s)
        history.append((z.copy(),metric,s['legal'].reshape(-1,3)))
        elite = z[np.argsort(-metric,kind='stable')[:5]]
        avg = elite.mean(0)
        cov = .22*cov+.78*np.cov(elite.T)+.001*np.eye(10)
    selected = np.stack([old['z'][i,96],face['z'][i,96],elite[0]])
    outcome = test(selected,TEST)
    z,metric,y = [np.stack(v) for v in zip(*history,strict=True)]
    legal = outcome['legal'].reshape(3,-1)
    np.testing.assert_array_equal(legal[2,[0,3,4]],y[-1,metric[-1].argmax()])
    return dict(i=i,z=z,metric=metric,y=y,selected=selected,legal=legal,
                approach=outcome['approach'].reshape(3,len(TEST),19),
                exit=outcome['exit'].reshape(3,len(TEST),9))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    old,face = C.load(),F.load()
    a,m,sim = L.setup(slot)
    train,test = C.R.B.packets(m)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            d = practice(a,m,sim,(train+test)[i],i,old,face)
            rows.append(d)
            print(i,d['legal'].sum(1),flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(path.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(path)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
