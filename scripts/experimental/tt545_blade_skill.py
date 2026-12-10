"""Learn and physically qualify independent blade velocity and face feedback."""
import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt544_flight_restoration as f
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt545_blade_skill')
PLAN=ROOT/'protocol.json'
PLANT=ROOT/'effector.json'
OUT=ROOT/'body-results.json'
N=8
V=.28
P=np.deg2rad(4.5)
EFFORT=.43
SEED=5451214
DEMAND=np.asarray([(v*V,p*P) for v,p in ((1,1),(1,-1),(-1,1),(-1,-1))])
SCALE=np.array([V,P,.014,.014])
NAMES=('basic','decoupled')
C,M,MP=f.C,f.M,f.MP


def mapper():return C.mapper()


def face(y):
    return y[3:]*np.where(y[4]>=0.,1.,-1.)


def measure(now,old):
    n=face(now)
    return np.array([float(n@((now[:3]-old[:3])*60.)),np.arcsin(np.clip(n[2],-1.,1.)),now[0],now[2]])


def ballfree(row):
    x=row.x
    return x is not None and x[4]<-1.10 and -.81<x[1]<-.64 and row.age is not None and abs(row.age)<1.e-8


def settle_start(c,source):
    r=f.Run(source)
    d=source['placements']['delivered'][c['leg']]
    opened=d['far_contact']['time']*60.
    stop=d['near_contact']['time']*60.-N-1
    while r.t<stop and not(r.done or r.capped):
        if r.t>opened and ballfree(r):return r
        a=r.cmd()
        if a['u']!=source['actions'][a['t']]:raise ValueError('Original public body prefix disagrees')
    return None


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    p=f.check();s=_read(f.ROOT/'authority.json')
    if s['advance'] or s['n']!=10:raise ValueError('Close TT544 first')
    samples=[]
    for c in p['cases']:
        if c['role']=='natural':continue
        d=_read(f.ROOT/f"case-{c['index']:02d}.json.gz")['nominal']
        t=d['at']['t'];y=mapper().predict([r['q'] for r in d['rows'] if t-12<=r['t']<=t])
        samples.extend(measure(a,b)[:2].tolist() for b,a in zip(y[:-1],y[1:]))
    values=np.asarray(samples)
    files=[Path(__file__),Path(f.__file__),f.PLAN,f.ROOT/'authority.json',Path(f.S.__file__),f.S.PLAN,f.S.QUOTA,
           f.motor.body.actuator.board.MAP,C.servo.phase.WEIGHTS,
           *sorted(f.ROOT.glob('case-*.json.gz'))]
    d=dict(schema='TT545-learned-velocity-and-orientation-native-body-qualification',
           roots=p['cases'],effort=EFFORT,horizon=N,demand=DEMAND.tolist(),
           public_attained_ranges=dict(speed_mps=np.quantile(values[:,0],[.10,.50,.90]).tolist(),
                     pitch_deg=np.rad2deg(np.quantile(values[:,1],[.10,.50,.90])).tolist(),
                     source='Last twelve observed prep clocks on each TT544 paid stock source. RGB-calibrated encoder map.'),
           separate='Targeted practice is body-only. In early precontact eight clocks, actual randomized continuous '
                    'body increments in all five usable motor axes teach the actuator from achieved encoders. No ball '
                    'flight, outcome or native body truth used for fitting. Actual appendages and TT537 shutter unchanged. '
                    'Measure native racket pose separately solely to verify physically achieved speed and angle.',
           teach='Body practice requests each independent sign combination of +/- .28m/s and +/- 4.5deg '
                 'relative to its exact unaltered nominal observed body path. This nominal path is an explicit '
                 'body-practice scaffold. It never appears in the deployed ball-playing readout.',
           control='Both comparison roles use same physical RGB-calibrated geometry, same fitted one-clock motor response, '
                   'same basic joint Jacobian columns, identical allocated signed L2 control budget. Basic treats '
                   'speed and pitch loops independently. Decoupled simultaneously satisfies both attained outputs '
                   'and penalizes other body translation. Use actual new encoder feedback each clock.',
           body_gate='Require >=3 distinct held body roots with all four achievable requests, at least two roots with '
                    'decoupled independent speed span >=.20m/s and pitch span >=5 deg, '
                    'median combined target error <=.90*basic, no larger median cross coupling, median orthogonal '
                    'position excursion <=24mm, and total actual effort <=1.10*basic. No retuning after held trials.',
           play='Only if body gate passes, four untouched ordinary missed and four actual paid natural receipts. '
                'Read current TT503 reference change to set velocity and current face requests, bounded by learned '
                'body exercise range. No nominal trajectory, externally supplied intercept or privileged near timing. '
                'Exact held incoming and current body controls, subsequent actual score continues naturally, no scaffold.',
           pins={str(path):_hash(path) for path in files})
    _write(PLAN,d);return d


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Frozen TT545 setup changed')
    return p


def actual_pose():
    # Evaluation only. The controller receives RGB, proprio and actual ref.
    a,_=M.WORLD[0];i=a.model.geom('learner_racket').id
    n=a.data.geom_xmat[i].reshape(3,3)[:,2]
    return np.r_[a.data.geom_xpos[i].copy(),n.copy()]


def features(q,old,ref):
    q=np.asarray(q)[:5];old=np.asarray(old)[:5];ref=np.asarray(ref)[:5]
    return np.r_[1.,q/.9,(q-old)/.035,(ref-q)/.12]


def tick(r,policy=None):
    a,res=M.WORLD[0];_,_,stride,lo,hi=res
    q,previous,ref=r.q.copy(),r.prev.copy(),r.ref.copy()
    pre=actual_pose()
    base=r.actor.command(r.x,q,ref,stride,lo,hi)
    u=base.copy()
    if policy is not None:
        x=policy(r,base)
        if np.linalg.norm(x)>EFFORT+1.e-8:raise ValueError('Unequal command budget')
        u[:5]=np.clip(u[:5]+x,np.maximum(-.8,(lo-ref)[:5]/stride[:5]),np.minimum(.8,(hi-ref)[:5]/stride[:5]))
    row=dict(t=r.t,q=q.tolist(),prev=previous.tolist(),ref=ref.tolist(),
        x=None if r.x is None else r.x.tolist(),u=u.tolist(),base=base.tolist(),pose_now=pre.tolist())
    r.rows.append(row)
    _,_,r.done,r.capped,_=a.exchange(u,MP.FAR_COMMAND)
    r.ref=np.clip(ref+stride*u,lo,hi);r.prev=q;r.t+=1
    row.update(q_next=a.joints.tolist(),pose_next=actual_pose().tolist())
    if not(r.done or r.capped):r.read()
    return row


def budget(u):
    return np.asarray(u)*min(1.,EFFORT/max(.001,np.linalg.norm(u)))


def source(c):
    return _read(Path(c['path']))['points'][c['point']]


def exercise(c,fit=None):
    p=source(c)
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        r=settle_start(c,p)
        if r is None:return dict(case=c,status='no_public_body_start')
        at=r.t;work=process_time();s=r.snapshot();request=[];baseline=[]
        for _ in range(N):
            row=tick(r);baseline.append(row)
            if row['u']!=p['actions'][row['t']]:raise ValueError('Nominal body path differs from stock')
            v=mapper().predict([row['q_next'],row['q']])
            request.append(measure(v[0],v[1]))
        values=np.asarray(request)
        if fit is None:
            probes=[]
            for k in range(6):
                rng=np.random.default_rng([SEED,c['index'],k])
                z=f.load(s);rows=[]
                for _ in range(N):
                    u=rng.normal(size=5);u*=EFFORT/max(.001,np.linalg.norm(u))
                    rows.append(tick(z,lambda row,base:u))
                probes.append(rows)
            return dict(case=c,status='resolved',start=at,baseline=baseline,probes=probes,cpu_s=process_time()-work)
        else:
            output=[]
            for j,target in enumerate(DEMAND):
                for mode in (NAMES if j%2 else NAMES[::-1]):
                    z=f.load(s)
                    rows=[]
                    for i in range(N):
                        v=values[i].copy();v[:2]+=target
                        rows.append(tick(z,lambda row,base:control(fit,row,base,v,mode)))
                    output.append(dict(mode=mode,desired=target.tolist(),rows=rows))
            return dict(case=c,status='resolved',start=at,baseline=baseline,courses=output,cpu_s=process_time()-work)


def normal_basis(q,p):
    _,n,J,Jn=f.motor.geometry(mapper(),q);sgn=1 if n[1]>=0 else -1
    n=n*sgn;Jn=Jn*sgn
    lift=np.array([0.,0.,1.])-n*n[2];lift/=max(.15,np.linalg.norm(lift))
    return np.r_[60*(face(p)@J)[None,:],(lift@Jn)[None,:],J[:1],J[2:3]]


def control(theta,r,base,goal,mode):
    w=np.asarray(theta);q=r.q;z=features(q,r.prev,r.ref)
    dq=np.r_[z,np.asarray(base)[:5]]@w
    pred=q.copy();pred[:5]+=dq
    p,nxt=mapper().predict([q,pred])
    predicted=measure(nxt,p)
    H=normal_basis(pred,nxt)@w[-5:,:].T
    K=f.vectors(np.asarray(r.x) if r.x is not None else np.array([0.,0.,1.,0.,-3.,0.]),q)
    A=H@K/SCALE[:,None];error=(np.asarray(goal)-predicted)/SCALE
    if mode=='basic':
        diag=np.diag(A[:2])
        output=diag*error[:2]/(.16+diag**2)
    else:
        penalty=np.array([1.,1.,.65,.65])
        output=np.linalg.solve(A.T@(penalty[:,None]*A)+.16*np.eye(2),A.T@(penalty*error))
    return budget(K@output)


def fit(p):
    if PLANT.exists():return _read(PLANT)
    X=[];Y=[];root=[]
    for c in p['roots']:
        if c['role']!='train':continue
        d=_read(ROOT/f"practice-{c['index']:02d}.json.gz")
        if d['status']!='resolved':continue
        for z in [d['baseline'],*d['probes']]:
            for r in z:
                X.append(np.r_[features(r['q'],r['prev'],r['ref']),r['u'][:5]])
                Y.append(np.asarray(r['q_next'])[:5]-r['q'][:5]);root.append(c['id'])
    if len(set(root))<4:raise ValueError('Not enough genuinely reached training roots for a body skill')
    B=np.asarray(X);Y=np.asarray(Y);root=np.asarray(root)
    regular=.03*np.eye(B.shape[1])
    weight=np.array([len(root)/(len(set(root))*sum(root==i)) for i in root])
    W=np.linalg.solve(B.T@(weight[:,None]*B)+regular,B.T@(weight[:,None]*Y))
    errors=[]
    for i in np.unique(root):
        a=root!=i;x=B[a];y=Y[a]
        v=np.linalg.solve(x.T@x+regular,x.T@y)
        pred=B[~a]@v
        errors.append(np.sqrt(np.mean((pred-Y[~a])**2)))
    out=dict(schema='tt545-measured-current-body-inverse',protocol=_hash(PLAN),weights=W.tolist(),
             windows=len(B),roots=len(set(root)),held_source_mean_dq_rms_mrad=float(1000*np.mean(errors)))
    _write(PLANT,out);print('TT545 fit',len(B),len(set(root)),out['held_source_mean_dq_rms_mrad'],flush=True)
    return out


def apply_body():
    p=check();rows=[]
    for c in p['roots']:
        if c['role']!='authority':continue
        path=ROOT/f"held-body-{c['index']:02d}.json.gz"
        if not path.exists():continue
        d=_read(path)
        if d['status']!='resolved':continue
        nom=np.asarray([measure(np.asarray(z['pose_next']),np.asarray(z['pose_now'])) for z in d['baseline']])
        local=[]
        for q in d['courses']:
            rows0=q['rows'];y=np.array([measure(np.asarray(z['pose_next']),np.asarray(z['pose_now'])) for z in rows0])
            actual=(y-nom)[-3:].mean(axis=0)
            error=float(np.linalg.norm((actual[:2]-q['desired'])/SCALE[:2]))
            changes=[np.asarray(z['u'])-z['base'] for z in rows0]
            effort=float(np.linalg.norm(changes))
            excursion=float(np.max(np.linalg.norm((y-nom)[:,2:],axis=1)))
            local.append(dict(mode=q['mode'],requested=q['desired'],achieved=actual.tolist(),error=error,
                              effort=effort,excursion=excursion))
        summary={}
        for mode in NAMES:
            L=[q for q in local if q['mode']==mode]
            to_span=lambda j: np.mean([q['achieved'][:2] for q in L if q['requested'][j]>0],axis=0)-np.mean(
                [q['achieved'][:2] for q in L if q['requested'][j]<0],axis=0)
            B=np.array([to_span(0),to_span(1)])
            normalized=B/SCALE[:2][None,:]
            summary[mode]=dict(v_span_mps=float(B[0,0]),pitch_span_deg=np.rad2deg(B[1,1]),
                cross=float(np.linalg.norm(normalized-np.diag(np.diag(normalized)))),
                error=float(np.median([q['error'] for q in L])),
                effort=float(np.sum([q['effort'] for q in L])),
                nuisance=float(np.median([q['excursion'] for q in L])))
        rows.append(dict(case=c,tests=local,modes=summary))
    metric={}
    for mode in NAMES:
        L=[r['modes'][mode] for r in rows]
        if L:metric[mode]=dict(**{k:float(np.median([z[k] for z in L])) for k in ('cross','error','nuisance')},
                             effort=float(np.sum([q['effort'] for q in L])),
                             two_axes=sum(x['v_span_mps']>=.20 and x['pitch_span_deg']>=5 for x in L))
    a,b=metric.get('basic',{}),metric.get('decoupled',{})
    ok=bool(len(rows)>=3 and b['two_axes']>=2 and b['error']<=.90*a['error'] and b['cross']<=a['cross']
            and b['nuisance']<=.024 and b['effort']<=1.10*a['effort'])
    result=dict(complete=len(rows),metrics=metric,rows=rows,go_to_play=ok,protocol=_hash(PLAN))
    _write(OUT,C.servo.util.normalize(result))
    print('TT545 held body',len(rows),metric,'advance',ok,flush=True)
    return result


def run(core,stage):
    p=check();C.worker([core])
    if stage in ('practice','body'):
        for c in p['roots']:
            if c['role']!='train':continue
            h=ROOT/f"practice-{c['index']:02d}.json.gz"
            if not h.exists():
                d=exercise(c)
                _write(h,C.servo.util.normalize(d));print('TT545 practice',c['id'],d['status'],flush=True)
        fit(p)
    if stage in ('held','body'):
        w=fit(p)['weights']
        for c in p['roots']:
            if c['role']!='authority':continue
            h=ROOT/f"held-body-{c['index']:02d}.json.gz"
            if not h.exists():
                d=exercise(c,w);_write(h,C.servo.util.normalize(d));print('TT545 held',c['id'],d['status'],flush=True)
        apply_body()


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','body','practice','held','report'))
    a.add_argument('--core',type=int,default=2)
    q=a.parse_args()
    if q.stage=='seal':print(seal()['public_attained_ranges'],flush=True)
    elif q.stage=='report':apply_body()
    else:run(q.core,q.stage)
