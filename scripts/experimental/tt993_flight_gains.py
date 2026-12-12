"""Estimate local control gains by applying identical actions to paired practice flights."""
from pathlib import Path
from time import process_time
from itertools import product
import sys
import numpy as np
from . import tt979_common_stroke as H
from .tt4_transfer_trial import _read,_write,_hash

V,A,S,C = H.T.V,H.A,H.S,H.T.C
ROOT = Path('artifacts/tt993_flight_gains')
PLAN = ROOT/'protocol.json'
RADIUS = np.array([.025,.020,.7])
BASIS = np.zeros((32,3))
BASIS[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__),V.PLAN,H.PLAN,Path(V.__file__),Path(C.__file__)]
    roots = []
    for r in _read(V.PLAN)['lessons']:
        if r['stable'] and r['key'][1]*1.6<=17:
            f = V.H.path(r['i'])
            files.append(f)
            roots.append(dict(r,src=str(f)))
    assert [r['i'] for r in roots]==[0,5]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    corners = np.array(list(product((-1,1),repeat=3)))*.75
    _write(PLAN,dict(pins=p['pins'],roots=roots,seed=993121226,diagonals=corners.tolist(),
        method='At the two stable fast right TT953 practice roots '
        'change projected width by 25 mm, cue height by 20 mm and '
        'projected travel time by .7 ticks in both directions. '
        'The training arena applies the translation and longitudinal '
        'speed delta defined on the public camera vector at this '
        'instant. Hold the issued prefix and arm fixed. A synthetic '
        'teacher exercise only. Give each side exactly the same 48 '
        'cosine action changes. From binary outcomes fit the slope '
        'of the mean successful adjustment around the same paid '
        'movement. Measure on all eight combined diagonal offsets '
        'including four small motor perturbations plus zero, vs '
        'the original and reversed gain on identical perturbations. '
        'No simulator state, optimization, sensory offsets or '
        'replay at deployment. Does not yet demonstrate live transfer.',
        decision='Require both reference wins. For trials on other '
        'real flights require at least eight net extra awards out of '
        '80, better than sign reversal and nonnegative on both '
        'sources. Report proportion of supported axis pairs. '
        'Otherwise stop the local linear adaptation.'))


def coords(x):
    t = (-1.50-x[1])/x[4]
    return np.array([x[0]+x[3]*t,x[2],60*t])


def perturb(x,h):
    # Define every shift in observed coordinates. No true ball data used.
    width,z,t = coords(x)+RADIUS*h
    u = np.array(x)
    u[0] = width-x[3]*t/60
    u[2] = z
    u[4] = 60*(-1.50-x[1])/t
    np.testing.assert_allclose(coords(u),coords(x)+RADIUS*h)
    return u-x


def learn(z,ok):
    slopes = []
    for a,b in ok:
        if a.sum() and b.sum():
            slopes.append(.5*(z[a].mean(0)-z[b].mean(0)))
        else:
            slopes.append(np.zeros_like(z[0]))
    return np.stack(slopes)


def exercise(a,m,r,p):
    lesson = _read(Path(r['src']))
    c = lesson['case']
    pt = A.episode(c['job'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    for u in pt['actions'][:lesson['t0']]:
        end,cap,_ = A.O.advance(a,np.asarray(u))
        assert not end and not cap
    d = np.array(r['drive'])
    x = np.array(lesson['history'][1]['x'])
    _,args = V.Q.block(m,pt,c['k'],c['lead'])
    assert np.array_equal(a.joints,args[1])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    def binary(h,changes):
        shift = perturb(x,h) if np.any(h) else np.zeros(6)
        old = a.ball.copy(),a.velocity.copy()
        try:
            a.ball[:] += shift[:3]
            a.velocity[:] += shift[3:]
            return C.teacher(env,d+BASIS@changes,args)[0]
        finally:
            a.ball[:],a.velocity[:] = old
    assert binary(np.zeros(3),np.zeros((1,3,5)))[0]
    rng = np.random.default_rng(p['seed']+r['i'])
    v = rng.normal(size=(24,3,5))*np.repeat([.03,.07,.13],8)[:,None,None]
    z = np.concatenate((v,-v))
    train = np.array([[binary(h,z),binary(-h,z)] for h in np.eye(3)])
    slopes = learn(z,train)
    rows = []
    for h in np.array(p['diagonals']):
        pred = np.einsum('i,ijk->jk',h,slopes)
        jitter = np.concatenate((np.zeros((1,3,5)),rng.normal(size=(4,3,5))*.02))
        y = binary(h,np.concatenate([jitter+sign*pred for sign in [0,1,-1]]))
        rows.append(y.reshape(3,5))
    counts = np.array(rows).sum((0,2))
    print(r['i'],train.sum(2),counts,flush=True)
    return dict(root=r['i'],x=x.tolist(),actions=z.tolist(),train=train.tolist(),slopes=slopes.tolist(),
        test=np.array(rows).tolist(),counts=counts.tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    C.compiled()
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    start = process_time()
    rows = []
    for r in p['roots']:
        with A.G.context(a),A.patch.object(A.P,'family',A.R.family),S.C.NEAR.local.partner.enabled([]):
            rows.append(exercise(a,m,r,p))
    y = np.array([r['counts'] for r in rows])
    b,l,rev = y.sum(0)
    ok = bool(l>=b+8 and l>rev and np.all(y[:,1]>=y[:,0]))
    print(y.sum(0),ok,round(process_time()-start,1))
    _write(ROOT/'summary.json.gz',dict(protocol=_hash(PLAN),rows=rows,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
