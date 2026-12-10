"""Challenge the causal attained-mode predictor on held physically enacted controls."""
from pathlib import Path
import numpy as np

from . import tt545_blade_skill as b,tt544_flight_restoration as body
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path('artifacts/tt550_attained_mode')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'held-body-effect.json'
MODEL=ROOT/'causal-mode.json'
TEST_NORM=.027
CONTEXT_RIDGE=3.5


def inputs(turn):
    f=b.features(turn['q'],turn['prev'],turn['ref'])
    u0=np.asarray(turn['base'])[:5]
    a=np.asarray(turn['u'])[:5]-u0
    return f,u0,a


def seal():
    if PLAN.exists():
        a=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in a['pins'].items()):raise ValueError('Sealed body-effect data changed')
        return a
    ROOT.mkdir(exist_ok=True)
    files=list(sorted(b.ROOT.glob('practice-*.json.gz')))+list(sorted(b.ROOT.glob('held-body-*.json.gz')))
    p=dict(schema='TT550-real-held-current-action-coupled-mode-authority',
           test_material=.027,interaction_ridge=3.5,late_runtime=False,
           split='All six TT545 ordinary body-practice roots fit. All four separate physically held TT545 '
                 'root first controls, each paired to exact unmodified at identical public state, assess direction. '
                 'The first successful native post-control observation is evidence only. No target instruction in fit.',
           model='Fit the same camera/encoder/stock-actuation nominal drift. Compare constant and present '
                 'q/rate/servo-lag-conditioned 5-axis local actuator sensitivity using one regularized fit each. '
                 'Apply the same calibrated forward geometry to counterfactual current commands in both. '
                 'Subtract the same estimated zero-action motion so only attributable actuation earns credit. '
                 'Units common to TT545 actual normal speed and pitch scales. Conditioned top SVD direction '
                 'constrained to observed speed/face actuation subspace. No repeated future commands or stroke prediction.',
           gate='Conditioned paired achieved effect RMS <=.90 of strong constant pose-aware comparator and '
                '< zero-change; advantage in >=3 of the 4 held roots; effect direction and independently observed '
                'within-root ranking no worse. The median realized achievable effect of selected directions must '
                'not decline on the held common two-dimensional action subspace. If fails, no physics.',
           pins={str(k):_hash(k) for k in [Path(__file__),Path(b.__file__),b.PLAN,b.OUT,
                    b.f.motor.body.actuator.board.MAP,*files]})
    _write(PLAN,p);return p


def fit():
    F=[];D=[];Y=[];R=[]
    for p in sorted(b.ROOT.glob('practice-*.json.gz')):
        d=_read(p)
        if d['status']!='resolved':continue
        for seq in [d['baseline'],*d['probes']]:
            for tr in seq:
                f,u0,da=inputs(tr)
                F.append(np.r_[f,u0]);D.append(da)
                Y.append(np.asarray(tr['q_next'])[:5]-tr['q'][:5])
                R.append(d['case']['id'])
    F=np.asarray(F);D=np.asarray(D);Y=np.asarray(Y);R=np.asarray(R)
    b0=F[:,1:16].mean(axis=0);scale=np.maximum(.04,F[:,1:16].std(axis=0))
    x=np.clip((F[:,1:16]-b0)/scale,-3.,3.)
    joint=np.einsum('ni,nj->nij',x,D).reshape(len(D),-1)
    X=np.c_[F,D];A=np.c_[X,joint]
    W=np.sqrt(np.array([len(R)/(len(set(R))*sum(R==i)) for i in R]))
    def ridge(z,pen):
        q=z*W[:,None];r=Y*W[:,None]
        return np.linalg.solve(q.T@q+np.diag(pen),q.T@r)
    shared=np.r_[np.ones(F.shape[1])*.08,np.full(5,.16)]
    constant=ridge(X,shared)
    adapted=ridge(A,np.r_[shared,np.full(joint.shape[1],CONTEXT_RIDGE)])
    return constant,adapted,b0,scale


def motor_maps(rows,fit):
    C,A,center,scale=fit
    f,u0,_=inputs(rows)
    base_dim=len(f)+len(u0)
    q=np.asarray(rows['q']).copy()
    n0=np.r_[f,u0]@C[:-5]
    x=np.clip((f[1:]-center)/scale,-3.,3.)
    E=A[base_dim+5:].reshape(len(x),5,5)
    cond=A[base_dim:base_dim+5]+np.einsum('i,ijk->jk',x,E)
    return q,n0,C[-5:],cond


def mapped(q,delta):
    nxt=q.copy();nxt[:5]+=delta
    a,v=b.mapper().predict([q,nxt])
    return b.measure(v,a)[:2]/b.SCALE[:2]


def effect(maps,rate,j):
    q,n0,B,H=maps
    X=(B,H)[j]
    da=np.asarray(rate)@X
    z0=mapped(q,n0)
    z=mapped(q,n0+da)
    return z-z0


def native_motion(t):
    return b.measure(np.asarray(t['pose_next']),np.asarray(t['pose_now']))[:2]/b.SCALE[:2]


def svd_mode(maps,E,j):
    response=np.column_stack([effect(maps,E[:,k]*.15,j)/.15 for k in range(E.shape[1])])
    return E@np.linalg.svd(response,full_matrices=False)[2][0]


def check_group(d,fit):
    zero=d['baseline'][0];state=[zero[k] for k in ('t','q','prev','ref','x','pose_now')]
    observed=native_motion(zero)
    maps=motor_maps(zero,fit)
    E=body.vectors(np.asarray(zero['x']),np.asarray(zero['q']))
    E=np.linalg.qr(E)[0][:,:2]
    branch=[]
    for p in d['courses']:
        a=p['rows'][0]
        if [a[k] for k in ('t','q','prev','ref','x','pose_now')]!=state:raise ValueError('Not a common measured held state')
        rate=np.asarray(a['u'][:5])-zero['u'][:5]
        if np.linalg.norm(rate)<TEST_NORM:continue
        actual=native_motion(a)-observed
        z=[effect(maps,rate,j) for j in (0,1)]
        branch.append(dict(action=rate,actual=actual,constant=z[0],conditioned=z[1]))
    if not branch:
        return dict(id=d['case']['id'],n=0)
    A=np.asarray([e['action'] for e in branch]);T=np.asarray([e['actual'] for e in branch])
    modes=[svd_mode(maps,E,j) for j in (0,1)]
    U=A@E
    s=np.linalg.svd(U,compute_uv=False)
    # The following attained-direction comparison interpolates only among
    # commands physically used at this held cue. It does not label a new shot.
    local=np.linalg.lstsq(U,T,rcond=.08)[0]
    ref=[np.linalg.norm(mode@E@local) for mode in modes]
    rnd=.5*(np.linalg.norm(local[0])+np.linalg.norm(local[1]))
    quant={}
    for k in ('constant','conditioned'):
        y=np.array([e[k] for e in branch])
        err=float(np.sum((y-T)**2))
        dot=np.sum(y*T,axis=1)/(np.maximum(.001,np.linalg.norm(y,axis=1)*np.linalg.norm(T,axis=1)))
        lhs=np.linalg.norm(y,axis=1);rhs=np.linalg.norm(T,axis=1)
        gx,gy=np.subtract.outer(lhs,lhs),np.subtract.outer(rhs,rhs)
        use=np.triu(np.ones_like(gx,dtype=bool),1)&(abs(gy)>.035)
        z=np.sign(gx[use]*gy[use])
        quant[k]=dict(sse=err,cosine=float(np.mean(dot)),rank=float(np.mean((z+1)/2.)) if len(z) else None,
                      selected_mode_attained_local=float(ref[0 if k=='constant' else 1]))
    return dict(id=d['case']['id'],n=len(branch),zero_sse=float(np.sum(T**2)),local_support=s.tolist(),
                randomized_orientation_proxy=float(rnd),summary=quant,branches=branch)


def run():
    p=seal();m=fit();Z=[]
    for f in sorted(b.ROOT.glob('held-body-*.json.gz')):
        d=_read(f)
        if d['status']=='resolved':Z.append(check_group(d,m))
    G=[r for r in Z if r['n']>0]
    n=sum(q['n'] for q in G)
    level={}
    for key in ('constant','conditioned'):
        level[key]=dict(rms=float(np.sqrt(sum(v['summary'][key]['sse'] for v in G)/n)),
            cosine=float(np.mean([v['summary'][key]['cosine'] for v in G])),
            power=float(np.mean([v['summary'][key]['selected_mode_attained_local'] for v in G])),
            rank=float(np.mean([v['summary'][key]['rank'] for v in G if v['summary'][key]['rank'] is not None])))
    zero=float(np.sqrt(sum(v['zero_sse'] for v in G)/n))
    improve=sum(g['summary']['conditioned']['sse']<g['summary']['constant']['sse'] for g in G)
    a,c=level['constant'],level['conditioned']
    go=bool(len(G)==4 and n>=20 and c['rms']<=a['rms']*.90 and c['rms']<zero and improve>=3
            and c['rank']>=a['rank'] and c['power']>=a['power'])
    result=dict(protocol=_hash(PLAN),held_roots=len(G),held_actual_alternatives=n,summary=level,zero_rms=zero,
                improved_held_roots=improve,go_to_native=go,compared_body_roots=Z)
    _write(OUT,b.C.servo.util.normalize(result))
    if go:_write(MODEL,b.C.servo.util.normalize(dict(protocol=_hash(PLAN),models=m,kind='conditional_current_motor')))
    print({k:v for k,v in result.items() if k!='compared_body_roots'})
    return result


if __name__=='__main__':run()
