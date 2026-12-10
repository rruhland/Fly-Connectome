"""Read pre-command camera/body risk cues on actual unchanged TT503 reaches."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from . import tt516_practice_plan as plan, tt416_optical_departure as optical
from . import tt507_paid_phase_course as servo
from . import tt510_court_runtime as speed
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=plan.ROOT;CORPUS=ROOT/'stock-corpus.json.gz';PRIOR=ROOT/'risk-prior.json'
M=plan.M;NEAR=plan.NEAR;BACKEND=None
KINDS=('legal','short','long','other')

def worker(cores):
    global BACKEND
    k=speed.fast_court();BACKEND=(k,k.__enter__());servo.worker(tuple(cores),False)

@lru_cache(maxsize=1)
def mapper():
    from . import tt475_impact_policy as body
    return body.body()[0]

def admitted(x):return x is not None and -.89<float(x[1])<-.49 and float(x[4])<-1.10

def cue(x,q,previous,elapsed):
    x=np.asarray(x);a,b=mapper().predict([q,previous])
    n=a[3:]/max(np.linalg.norm(a[3:]),1.e-6)
    if n[1]<0:n=-n
    v=(a[:3]-b[:3])*60./max(1,elapsed);g=x[:3]-a[:3];rel=v-x[3:];close=float(n@rel)
    h=np.clip((g[1]-.035)/max(.35,rel[1]),0.,.42);cross=g-h*rel
    return np.clip(np.array([(close*n[1]-x[4])/6.,(close*n[2]-x[5])/2.5,
                  np.hypot(cross[0],cross[2])/.25,(60.*h-13.)/11.]),-4.,4.)

def obs_departure(samples,t,stop):
    p=[(j,None if x is None else np.asarray(x)[:3]) for j,x in samples if j%2==0 and t<=j<stop]
    a=optical.describe(p,t);at=a.get('clock');V=[]
    if at is not None:
        for j,x in p:
            if x is None or j<at:continue
            if x[1]>-.46 or V and (j-V[-1][0]>4 or x[1]<V[-1][1][1]-.004):break
            V.append((j,x))
            if len(V)>=4:break
    dep=None
    if len(V)>1:
        dt=np.array([v[0] for v in V])/60.;s=dt-dt.mean();dep=s@np.asarray([v[1] for v in V])/(s@s)
    return dict(status=a['status'],v=dep,crossings=a['crossings'],progress=a['observed_forward_m'])

def stock_rows(rows,rails):
    A=servo.Expanded('phased');out=[]
    for r in rows:
        q=np.asarray(r['q']);x=None if r['x'] is None else np.asarray(r['x']);ref=np.asarray(r['ref']);_,_,_,age,target=A.inputs(x,q,ref)
        if not np.array_equal(servo.limited(target,ref,*rails),r['u']):
            raise ValueError('Stock phase clock/action disagrees with archived current command')
        out.append(dict(t=r['t'],x=r['x'],q=r['q'],ref=r['ref'],age=age))
    return out

def pack(g,rows,c,tag,s,meta=None,sparse=False):
    label=plan.views(g);D=g['placements']['delivered'];frames=[(q['t'],q['x']) for q in rows]
    alive=[z for z in rows if z['age']>0 and z['x'] is not None];R=[]
    for i,(o,d) in enumerate(zip(label,D,strict=True)):
        start=d['far_contact']['time']*60.;end=D[i+1]['far_contact']['time']*60. if i+1<len(D) else len(g['actions'])
        cand=next(((j,x) for j,x in enumerate(alive) if j>0 and start<=x['t']<end and admitted(x['x'])),None)
        take=None
        if cand:
            k,f=cand;past=alive[k-1]
            take=dict(t=f['t'],age=f['age'],x=f['x'],q=f['q'],ref=f['ref'],previous_tick=past['t'],previous_q=past['q'],
                      key=cue(f['x'],f['q'],past['q'],f['t']-past['t']))
        dep=None if sparse else obs_departure(frames,int(start),end)
        R.append(dict(**o,far_time=d['far_contact']['time'],contact_audit=None if d['near_contact'] is None else d['near_contact']['time'],
                      cut=take,stock_departure=dep))
    return dict(key=tag,id=c['id'],card=c,shot=s,rollin=meta,receipt=R,events=g['events'],placements=g['placements'],actions=g['actions'],
                physical_hash=digest_json([g[k] for k in ('actions','events','placements')]),terminal=(g.get('terminal') or {}).get('reason'),
                score=sum(x['paid'] for x in R),no_feed=not R)

def gather_job(job):
    mode,base,shot,tag,meta=job;start=process_time();wall=perf_counter();B=BACKEND[1];before=B.fast_calls
    if mode=='archive':
        old=_read(Path(base['file']))['points'][0];c=old['card'];shot=old['shot'];forced=old['actions']
    else:c=base;old=None;forced=None
    altered=meta.get('request') if meta else None
    def law(k,index):return tuple(altered) if altered is not None and index==meta['leg'] else plan.DRAW(k,index)
    with patch.object(NEAR.source,'far',NEAR.local.partner),patch.object(M,'draw',law),patch.object(NEAR.local.court.actor,'Player',servo.phase.Player):
        raw=NEAR.local.court.native(c,shot,'phased',forced=forced)
    g=raw['record'];terminal=raw['summary']['terminal'];g['terminal']=terminal or {}
    if old is not None and any(digest_json(old[k])!=digest_json(g[k]) for k in ('actions','events','placements')):
        raise ValueError('Failed exact archived stock action/event/placement equality')
    w=pack(g,stock_rows(g['public_demonstration'],M.WORLD[0][1][2:]),c,tag,shot,meta)
    if B.fast_calls<=before:raise ValueError('TT510 was not active')
    w.update(source=mode,actual_native=bool(terminal and terminal['kind']!='timeout'),cpu=process_time()-start,wall=perf_counter()-wall,
             known_archive=str(base['file']) if old is not None else None,backend_calls=B.fast_calls-before)
    if mode=='family':
        r=next((q for q in g['placements']['requested'] if q['leg']==meta['leg']),None)
        if r is not None and list(r['target'])!=list(altered):raise ValueError('Family request not used by the physical far actor')
        w['effective_target_recorded']=r is not None
    return servo.util.normalize(w)

def recovered(p):
    """Do not reissue a stock tape whose exact TT512 public rows we already have."""
    known={z['path']:z for z in _read(plan.archive.DATA)['rows'] if z['role']=='base'}
    R=[]
    for c in p['archives']:
        k=known.get(c['file'])
        if k is None:continue
        old=_read(Path(c['file']))['points'][0]
        z=[dict(t=t,x=x,q=q,ref=ref,age=age) for t,x,q,ref,age in
           zip(k['tick'],k['optics'],k['encoder'],k['reference'],k['age'],strict=True)]
        a=pack(old,z,old['card'],f"stock/{c['id']}",old['shot'],sparse=True)
        a.update(source='archive',actual_native=True,known_archive=c['file'],cpu=0.,wall=0.,backend_calls=0,reused_tt512=True)
        R.append(servo.util.normalize(a))
    return R

def jobs(p,include_families):
    J=[('archive',a,a['shot'],f"stock/{a['id']}",None) for a in p['archives']]
    J.extend(('fresh',a,p['shots'][str(a['id'])],f"stock/{a['id']}",None) for a in p['stock'])
    if include_families:
        cards={q['id']:q for q in p['archives']}
        for f in p['families']:
            c=cards[f['id']]
            for j,a in enumerate(f['requests']):
                J.append(('family',c['card'],c['shot'],f"family/{f['id']}/{j}",dict(leg=f['leg'],request=a,index=j)))
    return J

def census(cores,families=True):
    p=plan.seal();stamp=_hash(Path(__file__))
    A=_read(CORPUS) if CORPUS.exists() else dict(protocol=_hash(plan.PLAN),reader=stamp,rows=recovered(p))
    if A['protocol']!=_hash(plan.PLAN) or A['reader']!=stamp:raise ValueError('Different enrolled stock corpus')
    J=jobs(p,families);have={z['key']:z for z in A['rows']};todo=[z for z in J if z[3] not in have]
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=worker,initargs=(tuple(cores),)) as B:
            for z in B.imap_unordered(gather_job,todo,chunksize=1):
                have[z['key']]=z
                A['rows']=[have[x[3]] for x in jobs(p,True) if x[3] in have];_write(CORPUS,A)
                print('TT516 stock state',z['key'],z['score'],len(z['receipt']),sum(q['cut'] is not None for q in z['receipt']),z['actual_native'],flush=True)
    return A

def fit_labels(X,y,K):
    freq=Counter(K);weights=np.array([1./freq[g] for g in K])
    X=np.c_[np.ones(len(X)),X];D=np.eye(len(KINDS))[y]
    def f(p):
        Z=X@p.reshape(X.shape[1],-1);A=softmax(Z,axis=1);E=np.sum(-weights[:,None]*D*np.log(np.maximum(A,1.e-10)))+.30*(p@p)
        return E,(X.T@(weights[:,None]*(A-D))).ravel()+.6*p
    q=minimize(f,np.zeros(X.shape[1]*len(KINDS)),jac=True,method='L-BFGS-B');return q.x.reshape(X.shape[1],-1)

def fit_risk():
    p=plan.seal();s=_read(CORPUS);R=[z for z in s['rows'] if z['source']!='family']
    if len(R)!=len(p['archives'])+len(p['stock']):raise ValueError('Stock census incomplete')
    G=[dict(id=z['id'],scope=z['card']['exposure'],**o) for z in R for o in z['receipt'] if o['kind'] in KINDS]
    F=[x for x in G if x['cut'] is not None];X=np.asarray([z['cut']['key'] for z in F]);y=np.asarray([KINDS.index(x['kind']) for x in F])
    ids=np.asarray([z['id'] for z in F]);Z=np.zeros((len(F),len(KINDS)));P=Z.copy()
    for i in sorted(set(ids)):
        m=ids==i;W=fit_labels(X[~m],y[~m],ids[~m]);Z[m]=softmax(np.c_[np.ones(sum(m)),X[m]]@W,axis=1)
        P[m]=np.bincount(y[~m],minlength=len(KINDS))/(~m).sum()
    A=np.eye(len(KINDS))[y];power=[np.mean((v-A)**2,axis=0) for v in (P,Z)]
    W=fit_labels(X,y,ids)
    d=servo.util.normalize(dict(protocol=_hash(plan.PLAN),source=_hash(CORPUS),kinds=KINDS,coefficients=W,
        ordinary_n=len(R),actual=Counter(g['kind'] for g in G),cue=Counter(g['kind'] for g in F),no_feed=sum(g['no_feed'] for g in R),
        brier_classwise_frequency_then_model=power,assignments=[dict(id=f['id'],leg=f['leg'],p=Z[j],actual=f['kind']) for j,f in enumerate(F)]))
    _write(PRIOR,d);print('TT516 public stock risk',d['actual'],d['cue'],power,flush=True);return d

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('stock','course','fit'));a.add_argument('--cores',type=int,nargs='+',default=[2]);g=a.parse_args()
    if g.stage in ('stock','course'):census(g.cores,g.stage=='course')
    fit_risk()
