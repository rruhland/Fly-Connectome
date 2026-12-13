"""Fit a direct joint correction to measured contact errors via paired practice."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2300_low_response as R, tt2230_postbounce_authority as A
from .tt4_transfer_trial import _read,_write,_hash

P,L,W,T,C,B,N = R.P,R.L,R.W,R.T,R.C,R.B,R.N
ROOT = Path('artifacts/tt2301_learn_alignment')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'aligned.npz'
ROLES = ('prior','aligned','unpaired','uniform','failures')
SEED = 23011213


def design():
    ROOT.mkdir(exist_ok=True)
    assert not DATA.exists()
    files = [Path(__file__),Path(R.__file__),Path(A.__file__),R.PLAN,R.DATA,R.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(R.PLAN)['pins'],**W.T.G.B.A.pins(files)},roles=ROLES,seed=SEED,
        method='Learn a joint update from earlier TT2300 signed probes. Use measured '
        'effect of each motor coordinate on distance to the blade center, angle and '
        'speed at closest approach or impact. Aim to center low misses and rim hits '
        'while penalizing drift on legal returns. A regularized linear readout of '
        'public onset, posture estimate and projected height emits a single joint '
        'stroke. Compare unchanged TT2051, shuffled training inputs, constant input '
        'and omission of legal center constraints. No rollout or simulator feedback '
        'at inference. Reissue all nominal strokes. For prior and aligned reissue '
        'legal strokes with both signs of 1 mm onset height shift as a diagnostic. '
        'All sets historical. The training response was inspected before design.',
        gate='Require at least three additional legal returns and three extra face '
        'contacts on 59 later plus at least one extra award on 14 challenge. '
        'Maintain paired shift count on both. Credit context if ahead of unpaired '
        'and uniform on later. Credit preservation only if fewer wins lost and '
        'at least as many total awards as failures on later. No live promotion.'))


def signals(x,pose,eta,height):
    # The mirrored onset camera and body key includes the five joint positions.
    s = np.sign(pose[:,0])
    a = np.c_[x,abs(pose[:,0]),pose[:,1:4],s*(pose[:,4]+.56),eta,height]
    return a


def response(a,m,pose,paid):
    f = B.features(a,m)
    s = np.sign(pose[:,0,None])
    gap = m[:,:,:3]-a[:,:,4:7]
    n = f['normal']
    h = np.stack([s*gap[:,:,0],gap[:,:,2],s*n[:,:,0],n[:,:,2],f['speed']],2)
    scale = np.array([.04,.022,.09,.11,.55])
    # Keep the existing tilt. Use modest speed and lateral corrections only
    # when the approach currently fails. Costs in units of task tolerance.
    target = h[:,0].copy()
    target[:,0] = .006
    target[:,1] = -.019
    target[:,4] = 1.3
    desired = np.clip((target-h[:,0])/scale,-2.5,2.5)
    desired[paid] = 0.
    slopes = (h[:,1:11]-h[:,11:])/(2*R.STEP*scale)
    return np.clip(slopes,-2.5,2.5),desired


def train(d,height,role):
    features = signals(d['x'][:N],d['pose'][:N],d['eta'][:N],height[:N])
    avg = features.mean(0)
    sd = np.maximum(.01,features.std(0))
    inp = np.c_[np.ones(N),np.clip((features-avg)/sd,-2.,2.)]
    if role=='unpaired':
        inp = np.random.default_rng(SEED).permutation(inp)
    if role=='uniform':
        inp[:,1:] = 0.
    paid = d['legal'][:,0].astype(bool)
    slopes,desired = response(d['approach'],d['motion'],d['pose'][:N],paid)
    weight = np.where(paid,0. if role=='failures' else 1.5,1.)
    # Fit all 10 outputs jointly by least squares on observed local changes.
    basis = np.einsum('ni,njk->nkij',inp,slopes).reshape(N,5,-1)
    mat = (basis*weight[:,None,None]).reshape(N*5,-1)
    rhs = (desired*weight[:,None]).ravel()
    reg = .11*np.kron(inp.T@inp,np.eye(10))+6.*np.eye(mat.shape[1])
    coef = np.linalg.solve(mat.T@mat+reg,mat.T@rhs).reshape(-1,10)
    return dict(avg=avg,sd=sd,coef=coef)


def direct(x,pose,eta,height,model):
    f = signals(x,pose,eta,height)
    inp = np.c_[np.ones(len(f)),np.clip((f-model['avg'])/model['sd'],-2.,2.)]
    return np.clip(inp@model['coef'],-1.,1.)


def corrections(d,height):
    moves = [np.zeros_like(d['base'])]
    for role in ROLES[1:]:
        model = train(d,height,role)
        moves.append(direct(d['x'],d['pose'],d['eta'],height,model))
    return np.stack(moves,1)


def run(slot):
    design()
    a,m,sim = L.setup(int(slot))
    items = P.data(m)
    with np.load(R.DATA) as f:
        d = dict(f)
    height = np.array([it[-1] for it in items])
    with np.load(P.ROOT/'carry.npz') as v:
        np.testing.assert_array_equal(height,v['height'])
        np.testing.assert_array_equal([it[2] for it in items],v['prefix'])
    delta = corrections(d,height)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,it in enumerate(items):
            g,idx,prefix,c,latch,ref,q,eta,key,h = it
            np.testing.assert_array_equal(d['x'][i],key)
            z = d['base'][i]+delta[i]
            u = T.motion(ref,m.limits,q,eta,z)
            s,motion = C.trial(a,sim,c,latch,u)
            assert s['legal'][0]==d['initial_legal'][i]
            robust = np.zeros((2,2),bool)
            k = np.flatnonzero(s['legal'][:2])
            if len(k):
                for j,dz in enumerate([-.001,.001]):
                    robust[k,j] = P.D.score(a,sim,A.shifted(a,c,dz),latch,u[k])['legal']
            rows.append(dict(approach=s['approach'],motion=motion,legal=s['legal'],
                             exit=s['exit'],shifts=robust))
    np.savez_compressed(DATA,delta=delta,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    print(DATA)


if __name__=='__main__':
    run(sys.argv[1])
