"""Public raw DeepField passages and exact signed optical outcome contrasts."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import tt493_handoff_fit as handoff, tt493_handoff_window as window
from . import tt490_deep_reward as direct, tt490_reward_fit as previous
from . import tt416_optical_departure as sight
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt495_signed_contact');PLAN=ROOT/'protocol.json';OUT=ROOT/'public-corpus.json.gz'
RAW=(previous.stage_name('p1','native'),previous.POINTS,window.BASE)
BRANCHES=(previous.stage_name('p1','actual'),window.ROOT/'early-trials.json.gz',window.ROOT/'observed-trials.json.gz')
SOURCE=(*RAW,*BRANCHES,previous.stage_name('p1','cut'),previous.stage_name('p1','audit'),handoff.CUT,handoff.RESULT,
        direct.plant.PLANT,direct.body.actuator.board.MAP,Path(sight.__file__))
NEAR_Y=-1.065


def seal():
    if PLAN.exists():
        s=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in s['pins'].items()):raise ValueError('Changed observational source or physical protocol')
        return s
    s=dict(schema='tt495-observed-one-contact-mechanism',pins={str(f):_hash(f) for f in (*SOURCE,Path(__file__))},
           corpus='Use actual raw TT490 course and earlier exam points and the TT493 unmodified practice, plus all exact signed TT490 block-1 '
                  'and TT493 early/late alternatives. The earlier TT490 exam now becomes explicit factual calibration only. Never open '
                  'the TT493 independent roster. No new physics. Group ALL observations by original measured release across roles and clocks.',
           labels='Geometric closest-approach band inferred from actually visible stereo and optically calibrated paddle normals/pose changes. '
                  'No native hit time, ball, spin, paddle, future game outcome or target in any response feature. Native far events only delimit '
                  'actual earned reception windows and prove identical signed prefixes. Public near-outgoing speeds are measured after a confirmed turn, '
                  'with one-plane height and time, masked genuine missing frames, and official legal reward/actual powered reply separately.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,s);return s


@lru_cache(maxsize=1)
def mapper():return direct.body.body()[0]


def unit(x):
    x=np.asarray(x);return x/max(1.e-10,np.linalg.norm(x))


def frame(incoming):
    # A shared reference frame for a matched group, chosen before the first
    # differing command, not rotating with a treatment's attained blade.
    f=unit(-np.asarray(incoming,dtype=float));u=unit(np.array([0.,0.,1.])-f*f[2]);a=unit(np.cross(f,u))
    return np.asarray([a,f,u])


def vicinity(public,t,until):
    L=[a for a in public if t<=a['t']<min(until,t+28) and a['x'] is not None and a['t']%2==0
       and a['x'][1]<NEAR_Y and a['x'][4]<-.65]
    if len(L)<2:return None
    clocks=np.array([s['t'] for s in L]);Q=np.asarray([v['q'] for v in L]);X=np.array([v['x'] for v in L]);
    return interaction(clocks,X,mapper().predict(Q))


def interaction(t,X,P):
    """Optical geometric proxy for a face/edge passing interval, never contact labeling."""
    n=P[:,3:]*np.where(P[:,4:5]<0.,-1.,1.);d=X[:,:3]-P[:,:3];h=np.sum(d*n,axis=1);
    dd=np.diff(h);z=np.clip(-h[:-1]/np.where(abs(dd)>1.e-8,dd,1.e-8),0.,1.)
    p=d[:-1]+z[:,None]*np.diff(d,axis=0);m=n[:-1]+z[:,None]*np.diff(n,axis=0);m/=np.maximum(1.e-10,np.linalg.norm(m,axis=1)[:,None]);
    signed=np.sum(m*p,axis=1);offset=p-signed[:,None]*m;rad=np.linalg.norm(offset,axis=1);dt=np.diff(t)/60.;
    admissible=(dt>0.)&(dt<=.071)
    if not np.any(admissible):return None
    j=int(np.argmin(np.where(admissible,signed**2+.17*rad**2,np.inf)));
    v=X[j,3:]+z[j]*(X[j+1,3:]-X[j,3:]);v0=(P[j+1,:3]-P[j,:3])/dt[j]
    omega=np.cross(n[j],n[j+1])/dt[j];face=v0+np.cross(omega,offset[j]);g=face-v;approach=float(g@m[j]);slip=g-approach*m[j]
    return dict(vin=v.tolist(),normal=m[j].tolist(),face_speed=face.tolist(),offset=offset[j].tolist(),slip=slip.tolist(),
                body_speed=v0.tolist(),spin_proxy_face=omega.tolist(),radial=float(rad[j]),plane_gap=float(signed[j]),
                compression=approach,clock=float(t[j]+z[j]*(t[j+1]-t[j])),public_intervals=int(np.sum(admissible)),
                uncertainty=float(np.linalg.norm(np.diff(d,axis=0)[j])))


def departure(public,t,until):
    raw=[]
    for a in public:
        x=a['x'];j=a['t'];
        if j%2==0 and t<=j<min(until,t+65):raw.append((j,None if x is None else x[:3]))
    s=sight.describe(raw,t);V=[];clock=s.get('clock');outer=s['crossings'][1];
    if clock is not None:
        for j,x in raw:
            if x is None or j<clock:continue
            if x[1]>-.46:break
            if V and (j-V[-1][0]>4 or x[1]<V[-1][1][1]-.004):break
            V.append((j,x))
            if len(V)>=4:break
    speed=None;span=0
    if len(V)>=2:
        j=np.array([q[0] for q in V]);y=np.asarray([q[1] for q in V]);a=(j-j.mean())/60.;span=int(j[-1]-j[0]);
        speed=(a@y/(a@a)).tolist()
    return dict(status=s['status'],confirm=s['status']=='observed_outward',observed_velocity=speed,velocity_clocks=span,
                first_plane=s['crossings'][0],far_plane=outer,fly_to_plane_s=(outer[0]-clock)/60. if outer is not None else None,
                progress=s['observed_forward_m'],true_outward_observations=len(V))


def by_received(g,leg):
    A=rally_outcomes(g['events']);D=g['placements']['delivered'];R=g['public_demonstration'];
    if len(A)!=len(D):raise ValueError('Actual public receipt missing after full score')
    a=D[leg];start=a['far_contact']['time']*60.;end=D[leg+1]['far_contact']['time']*60. if leg+1<len(D) else R[-1]['t']+1
    return start,end,A[leg],R,a


def existing(g,leg):
    start,end,_,pub,_=by_received(g,leg);
    as_seen=g.get('cues',[]);
    if as_seen:
        r=[q for q in as_seen if start<=q['tick']<end];a=next((q for q in r if q['stage']=='observed'),None);
        if a is None:a=next((q for q in r if q['stage']=='early'),None)
        if a is not None:return a['tick'],a['stage']
    a=next((q for q in pub if start<=q['t']<end and q['x'] is not None and -.96<q['x'][1]<-.53 and q['x'][4]<-1.1),None)
    return (a['t'],'early') if a else (None,None)


def record(g,leg,t,stage,axis=None):
    st,end,score,public,v=by_received(g,leg);s=public[t];x=s['x'];U=frame(x[3:]) if axis is None else np.array(axis);
    if x is None or not st<=t<end:raise ValueError('Chosen clip is not an actually observed public incoming cue')
    onset=dict(tick=t,x=x,q=s['q'],ref=s['ref'],u=s['u'],previous_q=public[max(0,t-1)]['q']);
    return dict(leg=leg,phase=stage,start=onset,shared_frame=U.tolist(),impact_proxy=vicinity(public,t,end),
                optics=departure(public,t,end),legal=score['legal'],powered=score['powered'],winner=score['won_on_return'],
                point_legal=sum(q['legal'] for q in rally_outcomes(g['events'])),native_point_seconds=max(q['time'] for q in g['events']))


def archive():
    W=_read(RAW[0])['rows'];Z=_read(RAW[1])['rows'];T=_read(RAW[2])['rows'];
    wrapped={q['card']['id']:previous.native_rows(q) for q in W};q493={q['card']['id']:handoff.game(q) for q in T};
    raw0=[('p1',i,g) for i,g in wrapped.items()];raw1=[('retired-490-exam',p['card']['id'],p['game']) for q in Z if q['role']=='raw' for p in q['points']];
    raw2=[('493-unselected-practice',i,g) for i,g in q493.items()];nom=[];availability=Counter();paired=[];
    for source,i,g in raw0+raw1+raw2:
        for j,s in enumerate(rally_outcomes(g['events'])):
            availability[source+'_arrivals']+=1;availability[source+'_legal']+=s['legal'];cue,stage=existing(g,j)
            if cue is None:
                availability[source+'_no_public_cue']+=1;continue
            x=record(g,j,cue,stage);nom.append(dict(source=source,id=i,**x));
    E={q['id']:q for q in _read(previous.stage_name('p1','cut'))['cases']};J=_read(handoff.CUT);C={q['id']:q for q in J['picks']};
    birth=_read(handoff.RESULT); selected={t:{q['case']['id'] for q in birth[side]['native_rows']} for t,side in (('early','early'),('observed','late'))}
    for f,side in zip(BRANCHES,('p1','early','observed'),strict=True):
        source=_read(f)['rows'];K=E if side=='p1' else C;baseline=wrapped if side=='p1' else q493;
        grouped={}
        for g in source:
            i,j=map(int,g['key'].split('/'));q=K[i];leg=q['leg'];old=baseline[i];new=previous.native_rows(g) if side=='p1' else handoff.game(g)
            if side=='p1':
                tick=q['tick'];e=previous.isolate(old,new,q);m=float(e['motion']);stage='early';
                choice=([-1.05,0.],[1.05,0.],[0.,-1.05],[0.,1.05])[j]
            else:
                if i not in selected[side]:raise ValueError('Different authorized intervention roster')
                tick=q['cue'][side]['tick'];e=handoff.bridge(old,new,q,side);m=e['actual_command_max'];stage=side;choice=window.OPTIONS[j]
            a=grouped.get(i)
            if a is None:
                a=dict(id=i,leg=leg,phase=stage,source=side,control=record(old,leg,tick,stage),options=[]);grouped[i]=a
            b=record(new,leg,tick,stage,a['control']['shared_frame']);
            a['options'].append(dict(option=j,setpoint=choice,actual_action_mag=m,**b))
        paired.extend(grouped.values())
    return dict(factual=nom,signed=paired,coverage=dict(availability))


def run():
    p=seal()
    if OUT.exists():
        r=_read(OUT)
        if r['plan']!=_hash(PLAN):raise ValueError('Public archive identity changed')
        return r
    a=archive();a['plan']=_hash(PLAN);_write(OUT,a)
    print('TT495 public group inventory',len(a['factual']),len(a['signed']),a['coverage'],flush=True);return a


if __name__=='__main__':run()
