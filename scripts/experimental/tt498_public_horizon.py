"""Short-horizon body and optical prediction before any alternative is issued."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import tt495_contact_corpus as replay, tt495_signed_contact as strike
from . import tt493_handoff_window as handoff, tt493_handoff_fit as enrolled
from . import tt490_deep_reward as direct, tt490_reward_fit as first
from .tt480_coach_fit import stride
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt498_public_action_model')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'public-horizons.json.gz'
OUT = ROOT/'archive-identification.json'
FIT = ROOT/'frozen.json'
H = np.arange(0,16,2)
STRIDE = stride()
OPTIONS = ([0.,0.], *handoff.OPTIONS)
STAGES = ('p1','early','observed')


def seal():
    refs = (replay.PLAN,replay.OUT,strike.RULE,Path(replay.__file__),Path(strike.__file__),Path(__file__),
            Path(handoff.__file__),Path(direct.__file__),direct.plant.PLANT,direct.raw.source.MP.BANK)
    p = dict(schema='tt498-pre-action-body-response-and-optical-flight', pins={str(r):_hash(r) for r in refs},
             horizons=H.tolist(), options=OPTIONS,
             split='Leave one physical release out of every stage, action, optical and body fit, including outcome calibration. TT493 fresh/held roster untouched.',
             x='Public current camera and preceding two clocks only, measured current and previous joint angles/issued increments, current reference, known raw target, computed current feasible candidate action. Raw captures get no hidden interception, contacts, spin, teacher or future commands.',
             fit='Learn ordinary absolute multi-horizon body position and optical trajectory separately. Learn signed body increment as differences of actually paired branches, always one attained release out. Signed features are present actuator-feasible planned differences, action coefficients, and their interaction with measured pre-action body/ball state.',
             apply='Forecast incoming ball without modeling contact, predict achieved body under proposed direct feedback mode, summarize geometry with TT495 and score legal from actual prior outcomes. Replan only on first late public cue per receive, with no native scoring in execution.',
             baseline='Linear joint-rate and single-packet camera persistence, with existing TT482 predicting paired body differences using repeated feasible current proposal only. Previous achieved-command TT482 scores are not prospective and remain separate.',
             compare='For forecast utility require joint/task positional RMS to improve over persistence and conditioned TT482 before counting sign. For played outcomes, choose change only on a fixed .08 predicted probability advantage, at least two new actual legally powered returns and no loss of an always-legal control on release-out archived late stage (and show full points). Keep legal, powered, no-feed and ended point separate. If insufficient real signed authority/support, preallocate one bounded acquisition course; never pick from untouched assessment outcomes.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if not PLAN.exists():_write(PLAN,p)
    if _read(PLAN)!=strike.normalize(p):raise ValueError('TT498 design changed after the first run')
    return p


def array(x):return np.asarray(x,dtype=float)


@lru_cache(maxsize=1)
def bound_example():
    # Published actuator rails are used only to compute a proposed current
    # command. These static joint limits are checked with the physical runner
    # before deployment, and never taken from an incoming ball's future.
    return array([-1.9198621771937616,-1.7453292519943224,-1.69,-1.6580628494556928,-2.7438472969992493,-.17453297762778586]), array([1.9198621771937634,1.7453292519943366,1.69,1.6580627293335335,2.841206309382605,1.7453291995659765])


def public_state(P,t,lo=None,hi=None):
    s=P[t];a=P[max(0,t-1)];b=P[max(0,t-2)];x=array(s['x']);q=array(s['q']);ref=array(s['ref']);
    return state(x,q,ref,array(a['q']),array(a['u']),b['x'],t,direct.raw.Observation().base(x,q),lo,hi)


def state(x,q,ref,qold,uold,previous_x,t,target,lo=None,hi=None):
    b,c=bound_example()
    return dict(x=array(x),q=array(q),r=array(ref),previous=array(qold),last=array(uold),
                older=(None if previous_x is None else array(previous_x)),phase=t%2,base=array(target),
                lo=b if lo is None else lo,hi=c if hi is None else hi)


def feasible(s,d):
    return np.clip((np.clip(d,s['lo'],s['hi'])-s['r'])/STRIDE,-.8,.8)


def proposal(s,a):
    z=s['base'].copy();a=array(a)
    if np.any(a):z[:5]+=direct.pose_delta(s['x'],s['q'],a)
    return z


def xkey(s):
    x,old=s['x'],s['older']; pred=x[:3]-x[3:]*(2./60.)
    valid=old is not None and old[4]<-.8 and abs(old[1]-pred[1])<.12
    dx0=(x[3:]-old[3:]) if valid else np.zeros(3)
    dx1=(old[:3]-pred) if valid else np.zeros(3)
    y=np.r_[x-[0.,-1.08,1.08,0.,-3.6,0.],dx0,dx1*15.] / np.tile([.32,.38,.22,.85,1.40,1.2],2)
    return np.clip(np.r_[y,valid,s['phase']],-4.,4.)


def nominal_key(s):
    q=s['q'][:5]; r=s['r'][:5]; nominal=feasible(s,s['base'])[:5]
    return np.r_[1.,xkey(s),np.clip(np.r_[q, (q-s['previous'][:5])/.040, (r-q)/.140,
                   (s['base'][:5]-q)/.40,nominal/.60,s['last'][:5]/.60],-4.,4.)]


def direct_key(s,a):
    x=s['x'];d=proposal(s,a);goal=np.clip(d,s['lo'],s['hi']);original=np.clip(s['base'],s['lo'],s['hi']);
    u=feasible(s,d)-feasible(s,s['base']);p=(goal-original)[:5]
    relative=s['r'][:5]-s['q'][:5]
    context=xkey(s)[:6]
    a=array(a)
    key=np.r_[u[:5]/.60,p/.15,a, np.outer(a,context).flatten(), a[0]*np.clip(relative/.16,-2.5,2.5),
              a[1]*np.clip(relative/.16,-2.5,2.5),np.abs(a[0])*a[1]]
    return key,u[:5]


def linear_camera(x,h):
    base=np.repeat(x[None,:],len(h),axis=0);base[:,:3]+=h[:,None]/60.*x[3:];return base


def optical_key(s):
    k=xkey(s);return np.r_[1.,k,k[:6]**2,k[1]*k[[2,4,5]], k[[0,4,5]]*k[[3,2,4]]]


def view(P,t):
    q0=array(P[t]['q']); x0=P[t]['x'];B=[];C=[]
    for h in H[1:]:
        old=P[t+h] if t+h<len(P) else None;x=None if old is None else old['x']
        if old is not None:
            hq=array(old['q'])-q0
            if x is not None and x[4]>.60: hq=None
        else:hq=None
        B.append(None if hq is None else hq[:5]);
        # An optical label is an actually observed incoming packet, not a fictitious
        # continuation after an action-dependent reversal.
        C.append(x if x is not None and x[4]<-.80 and x[1] < x0[1]-.014 and x[1]>-1.80 else None)
    return B,C


def tapes():
    W=_read(replay.RAW[0])['rows'];Z=_read(replay.RAW[1])['rows'];T=_read(replay.RAW[2])['rows'];
    wrapped={q['card']['id']:first.native_rows(q) for q in W};now={q['card']['id']:enrolled.game(q) for q in T};
    raw=[(i,g) for i,g in wrapped.items()]+[(p['card']['id'],p['game']) for s in Z if s['role']=='raw' for p in s['points']]+list(now.items());
    a=_read(first.stage_name('p1','cut'))['cases'];d=_read(enrolled.CUT)['picks']; w={j['id']:j for j in a};n={j['id']:j for j in d};
    by={}
    for f,side in zip(replay.BRANCHES,STAGES,strict=True):
        for row in _read(f)['rows']:
            i,j=map(int,row['key'].split('/'));by[side,i,j]=first.native_rows(row) if side=='p1' else enrolled.game(row)
    return raw,wrapped,now,w,n,by


def make_data():
    seal()
    if DATA.exists():
        d=_read(DATA)
        if d['plan']!=_hash(PLAN):raise ValueError('Different actual archive')
        return d
    W,early,late,C1,C2,by=tapes();c=replay.run();ordinary=[];paired=[]
    for i,g in W:
        P=g['public_demonstration'];f={}
        for t,s in enumerate(P):
            x=s['x']
            if t<2 or x is None or not -.1>x[1]>-1.43 or x[4]>-1.1 or t%2!=0:continue
            f[t]=t
        for t in f:
            P0=public_state(P,t);q,x=view(P,t)
            if q[0] is not None and x[0] is not None:
                ordinary.append(dict(id=i,t=t,body_key=nominal_key(P0),camera_key=optical_key(P0),
                    q=q,x=x,now=P0['x'],persistence=(P0['q']-P0['previous'])[:5]))
    for z in c['signed']:
        i,j,stage=z['id'],z['leg'],z['source']; case=(C1 if stage=='p1' else C2)[i];
        base=(early if stage=='p1' else late)[i];t=z['control']['start']['tick'];P=base['public_demonstration'];
        state0=public_state(P,t);q0,x0=view(P,t);v=dict(id=i,leg=j,stage=stage,origin=state0,body=q0,camera=x0,
            control=z['control'],nominal_u=P[t]['u'], options=[])
        for item in z['options']:
            u=item['option'];pre=by[stage,i,u];P1=pre['public_demonstration'];q1,x1=view(P1,t);
            if pre['actions'][:t]!=base['actions'][:t] or not np.allclose(P1[t]['q'],P[t]['q']):
                raise ValueError('Not the same measured roll-in')
            key,_=direct_key(state0,item['setpoint']);v['options'].append(dict(row=item,body=q1,camera=x1,now_command=P1[t]['u'],key=key,
                pair_delta=[None if a is None or b is None else (b-a) for a,b in zip(q0,q1,strict=True)]))
        paired.append(v)
    d=strike.normalize(dict(plan=_hash(PLAN),factual=ordinary,paired=paired));_write(DATA,d)
    print('TT498 realized archive windows',len(ordinary),len({q['id'] for q in ordinary}),len(paired),flush=True);return d


def regression(X,Y,G,penalty):
    X,Y,G=map(array,(X,Y,G));freq=Counter(G);w=np.array([1./freq[i] for i in G]);A=X*np.sqrt(w[:,None]);B=Y*np.sqrt(w[:,None]);
    scale=np.maximum(np.sqrt(np.mean(X**2,axis=0)),.06);A/=scale
    return (np.linalg.solve(A.T@A+penalty*np.eye(A.shape[1]),A.T@B)/scale[:,None])


def fit(d,skip=None):
    body,camera,U = [],[],[]
    for j,h in enumerate(H[1:]):
        b,c=[],[]
        for o in d['factual']:
            if o['id']==skip:continue
            if o['q'][j] is not None:b.append((o['body_key'],o['q'][j],o['id']))
            if o['x'][j] is not None:
                prior=linear_camera(array(o['now']),np.array([h]))[0];c.append((o['camera_key'],array(o['x'][j])-prior,o['id']))
        z=[]
        for o in d['paired']:
            if o['id']==skip:continue
            for a in o['options']:
                if a['pair_delta'][j] is None:continue
                z.append((a['key'],a['pair_delta'][j],o['id']))
        body.append(regression(*zip(*b,strict=True),.45));camera.append(regression(*zip(*c,strict=True),.40));U.append(regression(*zip(*z,strict=True),.9))
    return dict(body=np.stack(body),camera=np.stack(camera),signed=np.stack(U))


def load_state(s):
    return {k:(array(v) if isinstance(v,list) else v) for k,v in s.items()}


@lru_cache(maxsize=1)
def prior_actuation():return array(_read(direct.plant.PLANT)['B'])


def predictions(s,fit,a=(0.,0.)):
    key,u=direct_key(s,a);x=s['x'];X=linear_camera(x,H);Xhat=X.copy();Xhat[1:]+=optical_key(s)@fit['camera'];
    q=s['q'];g=np.zeros((len(H),6));g[1:,:5]=nominal_key(s)@fit['body'];
    known=np.zeros_like(g);known[1:,:5]=key@fit['signed'];
    openloop=np.zeros_like(g);openloop[:,:5]=direct.plant.rollout(prior_actuation(),np.repeat(u[None,:],int(H[-1]),axis=0))[H];
    persistent=np.repeat((q-s['previous'])[None,:],len(H),axis=0)*H[:,None];
    return dict(learned=(Xhat,q+g+known),same_nominal_tt482=(Xhat,q+g+openloop),
                persistence=(X,q+persistent+openloop),unresponsive=(Xhat,q+g),
                learned_delta=known,tt482_delta=openloop)


def forecast_proxy(X,Q):
    keep=(X[:,1]<replay.NEAR_Y)&(X[:,4]<-.65)&(X[:,1]>-1.88)
    if np.count_nonzero(keep)<2:return None
    return replay.interaction(H[keep],X[keep],replay.mapper().predict(Q[keep]))


def readout(s,path):
    a=dict(shared_frame=replay.frame(s['x'][3:]), start={'x':s['x']},
           impact_proxy=forecast_proxy(*path), optics={'observed_velocity':None})
    return strike.make(a)


def outcome(c,skip):
    # TT495's factual-only fit already recognized all four manifested
    # late rescues with actually attained motion. Keep that readout unchanged.
    nom,_=strike.whole_group(c)
    return strike.response_model(nom,[],skip,'impulse'),strike.outcome_model(nom,[],skip)


def grade(s,path,model):
    m=readout(s,path);r,g=model;v=strike.estimate(m,r,'impulse');
    return strike.legal_probability(m,v,g),m['row']['impact_proxy'],v


def choose(options,method,epsilon=.08):
    r=options[0];p0=r['estimate'][method]['pay'];
    v=[q for q in options[1:] if q['estimate'][method]['pay'] is not None]
    if not v or p0 is None:return r
    b=max(v,key=lambda q:q['estimate'][method]['pay']);
    return b if b['estimate'][method]['pay']>p0+epsilon else r


METHODS=('learned','same_nominal_tt482','persistence','unresponsive')


def fold(d,observations,i):
    f=fit(d,i);o=outcome(observations,i)
    groups=[]
    for g in d['paired']:
        if g['id']!=i:continue
        state=load_state(g['origin']);A=[];
        for branch in [dict(row=g['control'],body=g['body'],camera=g['camera'],actual_u=g['nominal_u'],pair_delta=[None]*len(H[1:])),*g['options']]:
            row=branch['row'];a=row.get('setpoint',[0.,0.]);pred=predictions(state,f,a);W={}
            target=proposal(state,a);current=feasible(state,target);meas=array(branch.get('now_command',branch.get('actual_u')));
            for k in METHODS:
                path=pred[k];p,b,v=grade(state,path,o)
                W[k]=dict(pay=p,proxy=b,velocity=v,ball=path[0][1:],q_delta=(path[1]-state['q'])[1:,:5],
                          board=replay.mapper().predict(path[1])[1:]);
            M=np.array([state['q'] if q is None else state['q']+np.r_[q,0.] for q in branch['body']]);
            A.append(dict(option=row.get('option',-1),legal=row['legal'],powered=row['powered'],point=row['point_legal'],estimate=W,
                          actual_proxy=row['impact_proxy'],measured_q=branch['body'],measured_ball=branch['camera'],
                          measured_board=replay.mapper().predict(M),
                          actual_delta=branch['pair_delta'],pred_signed=pred['learned_delta'][1:,:5],prior_signed=pred['tt482_delta'][1:,:5],
                          command_exact=np.max(abs(current-meas)),observed_velocity=strike.measure(row)))
        groups.append(dict(id=i,stage=g['stage'],leg=g['leg'],rows=A))
    return groups


def error(v):
    q=np.asarray(v);return None if not len(q) else float(np.sqrt(np.mean(q**2)))


def summarize(r):
    C=Counter();B={int(h):{k:[] for k in ('learned','tt482','zero','prior_pose','learned_pose','camera','camera_persistence',
         'relative_learned','relative_persistence','relative_tt482','normal_learned','normal_persistence','normal_tt482')} for h in H[1:]};pairs={k:[] for k in METHODS}
    for g in r:
        rows=g['rows'];z=rows[0];
        for k in METHODS:
            a=choose(rows,k);optimal=choose(rows,k,0.);pairs[k].append(dict(id=g['id'],leg=g['leg'],option=a['option'],unchanged_count=z['point'],chosen_count=a['point'],
                legal_gain=not z['legal'] and a['legal'],new_powered=not z['legal'] and a['powered'],lost_legal=z['legal'] and not a['legal'],
                potential_change=not z['legal'] and any(q['powered'] for q in rows[1:]), forced_gain=not z['legal'] and optimal['powered'],
                nominal_pay_prediction=z['estimate'][k]['pay'],choice_pay_prediction=a['estimate'][k]['pay'],
                supported=a['estimate'][k]['pay'] is not None));
        for a in rows:
            C['branch']+=1;C['cur_command_parity']+=a['command_exact']<1.e-10
            b=a['estimate']['learned'];bb=a['estimate']['persistence'];
            for j,h in enumerate(H[1:]):
                e=B[int(h)];v=a['actual_delta'][j]; q=a['measured_q'][j];X=a['measured_ball'][j];
                if q is not None:
                    for k,k0 in [('prior_pose','persistence'),('learned_pose','learned')]: e[k].append(a['estimate'][k0]['q_delta'][j]-q)
                if X is not None:
                    e['camera'].append(b['ball'][j][:3]-array(X)[:3]);e['camera_persistence'].append(bb['ball'][j][:3]-array(X)[:3]);
                if q is not None and X is not None:
                    actual=a['measured_board'][j]
                    for nm,m in [('learned','learned'),('persistence','persistence'),('tt482','same_nominal_tt482')]:
                        z0=a['estimate'][m];ba=z0['board'][j]
                        e[f'relative_{nm}'].append((z0['ball'][j][:3]-ba[:3])-(array(X)[:3]-actual[:3]))
                        e[f'normal_{nm}'].append(ba[3:]-actual[3:]);
                if v is not None:
                    e['learned'].append(a['pred_signed'][j]-v);e['tt482'].append(a['prior_signed'][j]-v);e['zero'].append(v)
    return dict(coverage=C,body_error={str(h):{k:dict(rms=error(v),n=len(v)) for k,v in q.items() if len(v)} for h,q in B.items()},
                choices=pairs,totals={k:{x:sum(row[x] for row in p) for x in ('legal_gain','new_powered','lost_legal','potential_change','forced_gain','unchanged_count','chosen_count','supported')} for k,p in pairs.items()})


def run():
    d=make_data();public=replay.run();groups=[]
    for i in sorted({g['id'] for g in d['paired']}):groups+=fold(d,public,i)
    summary={s:summarize([q for q in groups if q['stage']==s]) for s in STAGES};
    late=summary['observed'];m=late['totals']['learned'];E=late['body_error'];
    body_pass=all(E[str(k)]['learned']['rms']<min(E[str(k)]['tt482']['rms'],E[str(k)]['zero']['rms']) and
        E[str(k)]['learned_pose']['rms']<E[str(k)]['prior_pose']['rms'] and
        E[str(k)]['relative_learned']['rms']<E[str(k)]['relative_persistence']['rms'] for k in (4,6,8));
    decision_pass=m['new_powered']>=2 and m['lost_legal']==0;
    r=strike.normalize(dict(schema='tt498-pre-action-leave-whole-release-out',protocol=_hash(PLAN),data=_hash(DATA),groups=groups,
                            split=summary,body_pass=body_pass,played_choice_pass=decision_pass,advance=body_pass and decision_pass));
    _write(OUT,r)
    if r['advance']:
        _write(FIT,strike.normalize(dict(protocol=_hash(PLAN),learned=fit(d),grade=outcome(public,None))))
    print('TT498 archive',body_pass,decision_pass,late['totals'],flush=True);return r


if __name__=='__main__':run()
