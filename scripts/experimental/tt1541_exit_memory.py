"""Learn which part of a stroke's own estimated error merits correction."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt1540_after_six as H, tt1282_fast_consensus as X, tt1155_practice_archive as A
from .tt4_transfer_trial import _read,_write,_hash

D,P,E = H.D,H.P,H.P.T.E
ROOT = Path('artifacts/tt1541_exit_memory')
PLAN = ROOT/'protocol.json'
NAMES = ['ordinary','full','reverse','half','strong','center','depth','lateral','direct','paired','global','shuffled']


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (H,D,P,P.T,E,E.B,A,X,X.U,P.E)]
    files += [Path(__file__),E.MODEL,P.V.C.L.F.CPP]
    for src in (H,D):
        files += [src.DATA,src.PLAN,src.ROOT/'summary.json']
        files += [Path(r['f']) for r in _read(src.ROOT/'summary.json')['rows']]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        names=NAMES,method='Group experience by anticipated error in the ordinary stroke '
        'at +10. Compare the prior, full TT1001 response, its reverse, half, '
        '1.6x and its face, depth or lateral terms alone. Direct uses all error '
        'terms under a fixed larger margin. Compare paired legal improvement '
        'on similar ordinary predictions, global pooling and shuffled contexts. '
        'No simulated counterfactuals during play. Learn on 82 mixed arrivals '
        'with launch and release excluded. Transfer all to 40 separate earned '
        'TT1502 and TT1507 shots. Fixed archived optics through the readout, '
        'recompute all feedback. Ordinary retained for unsupported gestures. '
        'Historical isolated development, no game claims.',
        gate='Seek >=3 net on mixed, >=2 net and <=1 loss on transfer, above global '
        'and shuffled on transfer before live tests. Also test fixed full vs reverse.'))


def packets(m,r):
    w,tape,mem = X.initial(r)
    seen = []
    gesture = E.B.gesture
    def capture(*a):
        p = gesture(*a)
        if p is not None:
            seen.append(p)
        return p
    with patch.object(E.B,'gesture',capture):
        d,n = X.raw(m,mem,w,tape,'prior')
    assert len(seen)<=1
    return d,n,seen[0] if seen else None


def alternatives(p,models):
    coeff,note = E.target(p,models)
    f,y,j,pos = E.anticipate(p)
    b,c = models
    y += f@b
    j += E.B.SCALE[:,None]*(np.vstack((j/E.B.SCALE[:,None],np.eye(5))).T@c).T
    radius = np.linalg.norm(y[:2])
    v = y[2:]
    root = np.sqrt(max(.01,v[2]**2+19.62*(pos[2]+.015-.78)))
    t = (v[2]+root)/9.81
    denom = 1.+.08*max(0.,v[1])*t
    landing = pos[:2]+[0.,.03]+t*v[:2]/denom
    np.testing.assert_allclose(landing,note['landing'],rtol=0.,atol=1.e-10)
    flight = (np.eye(2,3)*(t/denom)+np.outer(v[:2],np.array([0.,-.08*t*t,t/root])/denom**2))@j[2:]
    dxy = np.clip(landing,[-.25,.64],[.25,.85])-landing
    rhs = np.r_[min(0.,.047-radius)/.016,dxy/[.30,.27],np.zeros(3)]
    op = np.vstack([(y[:2]/max(.002,radius))@j[:2]/.016,flight/np.array([.30,.27])[:,None],j[2:]/1.2])
    components = np.linalg.solve(op.T@op+.26**2*np.eye(5),op.T*rhs)
    def bound(a):
        edit = np.einsum('i,ijk->jk',a,p['basis'])
        return a/max(1.,np.max(np.abs(edit))/.64,np.linalg.norm(a)/2.65)
    actions = np.array([0*coeff,coeff,-coeff,.5*coeff,1.6*coeff,bound(components[:,0]),
                 bound(components[:,2]),bound(components[:,1]),bound(components.sum(1))])
    feature = np.clip(np.r_[landing/[.44,.50],y[:2]/.045,(p['z'][0]-.1)/.065,
                              v/[1.2,1.25,1.5]],-4.,4.)
    return feature,np.einsum('ni,ijk->njk',actions,p['basis'])


def trial(a,sim,m,r,cut):
    d,n,p = packets(m,r)
    alt = np.zeros((9,32,5))
    x = None
    if p:
        x,z = alternatives(p,m.models)
        np.testing.assert_allclose(d[4:14],p['drive'],atol=1.e-9,rtol=0.)
        alt[:,4:14] = z
    cut.restore(a)
    args = (m.actor.gain,*cut.args[1:])
    out = []
    measure = X.U.P.T.measure
    def log(*aa):
        out.append(measure(*aa))
        return out[0]
    with patch.object(X.U.P.T,'measure',log):
        y,_ = X.U.trial(sim,args,d+alt,np.full(len(alt),n),np.zeros((len(alt),6,5)),r['latch'])
    assert y[0]==r['paid']
    if r['touched']:
        np.testing.assert_allclose(out[0]['exit'][0,2:5],r['exit'],rtol=0.,atol=1.e-7)
    pt = D.read(Path(r['f']))['points'][r['j']]
    return dict(panel=r['panel'],prefix=r['prefix'],launch=r['launch'],release=A.finger(pt['shot']),
                x=None if x is None else x.tolist(),legal=y.tolist())


def choose(rows,r):
    others = [t for t in rows if t['x'] and t['launch']!=r['launch'] and t['release']!=r['release']]
    if not r['x'] or not others:
        return [0]*3
    y = np.array([t['legal'] for t in others],float)
    delta = y-y[:,:1]
    d = np.linalg.norm(np.array([t['x'] for t in others])-r['x'],axis=1)
    w = np.exp(-.5*(d/max(1.,np.sort(d)[min(7,len(d)-1)]/2))**2)
    def best(weights):
        score = weights@delta-.5*np.sqrt((weights**2)@(delta**2))
        score[0] = .11
        return int(score.argmax())
    return [best(w),best(np.ones(len(w))),best(np.random.default_rng(15411212).permutation(w))]


def report(rows):
    train = [r for r in rows if r['panel'].startswith('tt')]
    tests = [r for r in rows if r not in train]
    assert len(train)==82 and len(tests)==40
    def stats(rr):
        y = np.array([r['legal'] for r in rr])
        idx = np.array([choose(train,r) for r in rr])
        v = np.c_[y,np.take_along_axis(y,idx,axis=1)]
        return dict(n=len(rr),active=sum(bool(r['x']) for r in rr),legal=v.sum(0).tolist(),
                    saved=(v&~v[:,:1]).sum(0).tolist(),lost=(~v&v[:,:1]).sum(0).tolist(),
                    possible=int(y.any(1).sum()),picks=idx.tolist())
    result = {name:stats(rr) for name,rr in [('train',train),('transfer',tests),
                    *((k,[r for r in tests if r['panel']==k]) for k in ['1502','1507'])]}
    a,b = (result[k]['legal'] for k in ('train','transfer'))
    ok = (a[9]>=a[0]+3 and b[9]>=b[0]+2 and b[9]>max(b[10:]) and result['transfer']['lost'][9]<=1)
    return result,ok


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim,m = P.cache._env(a).engine.predict,P.T.motor('prior')
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,cut,latch in D.load(m,6):
            row = dict(r,j=r['point'],k=r['leg'],exit=r['checks'][2]['exit'],latch=latch)
            rows.append(trial(a,sim,m,row,cut))
        for r,cut in H.load(m):
            rows.append(trial(a,sim,m,r,cut))
    stats,ok = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,passed=ok,cpu=process_time()-start))
    print(NAMES,ok)
    for k,v in stats.items():
        print(k,{s:t for s,t in v.items() if s!='picks'})


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
