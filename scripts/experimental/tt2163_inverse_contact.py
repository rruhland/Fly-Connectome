"""Learn a direct motor from prior contact effects, including failed attempts."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2161_face_audit as B
from .tt4_transfer_trial import _read,_write,_hash

C = B.C
R,P,F,K,L,W = C.R,C.P,C.F,C.K,C.L,C.W
ROOT = Path('artifacts/tt2163_inverse_contact')
PLAN = ROOT/'protocol.json'
MODES = ('both','wins','unconditioned')
TARGETS = ('rim','face')
N = 31


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(B.__file__),Path(C.__file__),B.ROOT/'summary.json',
             F.ROOT/'summary.json',F.ROOT/'original.npz',C.H.DATA,R.DATA]
    _write(PLAN,dict(pins={**_read(B.ROOT/'summary.json')['pins'],**W.T.G.B.A.pins(files)},
        method='Use all distinct delayed TT2133 proposals through attempt 96 on '
        'earlier 31. Learn the joint correction conditional on achieved two-axis '
        'contact offset, face normal, normal speed and gap, with the public '
        'onset camera and joints as context. Target the median of earlier '
        'selected successes separately for edge and front face. Fit weighted '
        'ridge near the desired contact. Compare wins only and dropping '
        'effect conditioning. Use no teacher or simulator at inference. '
        'First apply to 12 and six disjoint development arrivals, retaining '
        'every failed approach. Report movement toward the requested impact, '
        'actual awards and signs of interference with ordinary success.',
        gate='Continue for four legal returns on 12 and two on six, or at '
        'least six additional intended contacts and two extra legal awards '
        'on 18 relative to neutral. Credit failure information only with '
        'two more total awards and no drop on either group vs wins.'))


def effect(a,m,sign):
    f = B.features(a,m)
    n = f['normal']
    dx = np.cross(n,[0.,0.,1.])
    dx /= np.maximum(np.linalg.norm(dx,axis=-1,keepdims=True),1.e-10)
    dy = np.cross(dx,n)
    offset = m[...,:3]-a[...,4:7]
    return np.stack([B.dot(dx,offset)*sign,B.dot(dy,offset),n[...,0]*sign,n[...,2],
                     f['speed'],f['height']],axis=-1)


def target_set(d):
    # Never look beyond the practice split, including for feature normalization.
    a,m = (d[k][:N,96] for k in ('approach','motion'))
    sign = np.sign(d['q'][:N,0])
    e = effect(a,m,sign)
    f = B.features(a,m)
    return {k:np.median(e[f[k]&d['legal'][:N,96]],axis=0) for k in TARGETS}


def key(t,q,eta):
    b = W.key([t],None,0)
    return np.r_[b,abs(q[0])/.20,q[1:4]/[.06,.08,.08],eta/2.]


def keys():
    with np.load(F.ROOT/'original.npz') as f:
        start = f['keys'][:N,0,:11]
    optics = R.B.Z.E.bank()[2]
    with np.load(C.H.DATA) as f:
        poses = [K.predict(x,optics) for x in f['packets'][:N,0]]
    return np.stack([np.r_[b,abs(q[0])/.2,q[1:4]/[.06,.08,.08],eta/2.]
                     for b,(q,eta) in zip(start,poses,strict=True)])


def fit(d,x,target,mode):
    a,m = (d[k][:N,:96] for k in ('approach','motion'))
    e = effect(a,m,np.sign(d['q'][:N,:1]))
    z = d['z'][:N,:96]
    idx = np.r_[0:24,29:48,53:72,77:96]
    offset = (e-target)/[.040,.046,.11,.095,.55,.028]
    w = np.exp(-.18*np.square(offset).sum(-1))*(a[...,18]>0)
    if mode=='wins':
        w *= d['legal'][:N,:96]
    w = w[:,idx]
    w /= np.maximum(w.sum(1,keepdims=True),1.)
    w /= w.sum()
    center = x.mean(0)
    context = np.broadcast_to((x-center)[:,None,:],(*w.shape,x.shape[1]))
    design = np.concatenate([np.ones((*w.shape,1)),context,offset[:,idx]*(mode!='unconditioned')],axis=-1)
    h = design.reshape(w.size,-1)
    r = h.T*w.ravel()
    prior = np.diag([0.]+[.13]*len(center)+[.017]*6)
    coef = np.linalg.solve(r@h+prior,r@z[:,idx].reshape(-1,10))
    # At the requested contact the final six regressors are exactly zero.
    return center,coef[:len(center)+1]


def predict(x,model):
    center,coef = model
    return np.r_[1.,x-center]@coef


def models(d):
    x = keys()
    targets = target_set(d)
    return [fit(d,x,targets[k],mode) for k in TARGETS for mode in MODES]


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    d = C.load()
    fits = models(d)
    a,m,sim = L.setup(0)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,p,w,c,latch) in enumerate(train+test):
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            x = key(t,q,eta)
            if i<N:
                np.testing.assert_allclose(x,keys()[i],atol=1.e-10)
            z = np.stack([np.zeros(10)]+[predict(x,model) for model in fits])
            u = P.motion(t,m.limits,q,eta,z,C.A.J)
            s,motion = C.trial(a,sim,c,latch,u)
            rows.append(dict(i=i,z=z,x=x,legal=s['legal'],motion=motion,approach=s['approach'],
                             exit=s['exit'],sign=np.sign(q[0]),moves=u))
    f = ROOT/'effects.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'effects.json',dict(plan=_hash(PLAN),data=_hash(f)))


def report():
    f = ROOT/'effects.npz'
    assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
    d = C.load()
    targets = target_set(d)
    with np.load(f) as u:
        for k in ('motion','approach','legal','exit'):
            np.testing.assert_array_equal(d[k][:,0],u[k][:,0])
        y = u['legal'].astype(bool)
        h = B.features(u['approach'],u['motion'])
        effects = effect(u['approach'],u['motion'],u['sign'][:,None])
        for j,model in enumerate(models(d),1):
            np.testing.assert_allclose([predict(x,model) for x in u['x']],u['z'][:,j],atol=1.e-10)
    stats,passed,feedback = {},[],[]
    for i,k in enumerate(TARGETS):
        intended = h[k]
        if k=='rim':
            intended &= (effects[...,1]<0)&(h['height']>0)
        distance = np.linalg.norm((effects-targets[k])/[.04,.046,.11,.095,.55,.028],axis=-1)
        def grade(j):
            return dict(train=int(y[:N,j].sum()),fourth=int(y[N:43,j].sum()),varied=int(y[43:,j].sum()),
                total=int(y[N:,j].sum()),intended=int(intended[N:,j].sum()),
                matched=int((intended[N:,j]&y[N:,j]).sum()),error=float(np.median(distance[N:,j])),
                wins=np.flatnonzero(y[N:,j]).tolist())
        v = dict(neutral=grade(0),**{m:grade(1+i*len(MODES)+j) for j,m in enumerate(MODES)})
        stats[k] = v
        a,b,c = (v[r] for r in ('both','neutral','wins'))
        if (a['fourth']>=4 and a['varied']>=2) or (a['intended']>=b['intended']+6 and a['total']>=b['total']+2):
            passed.append(k)
        if a['total']>=c['total']+2 and a['fourth']>=c['fourth'] and a['varied']>=c['varied']:
            feedback.append(k)
    return dict(pins=W.T.G.B.A.pins([PLAN,f,f.with_suffix('.json')]),stats=stats,passed=passed,feedback=feedback,
                targets={k:v.tolist() for k,v in targets.items()})


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'],s['feedback'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
