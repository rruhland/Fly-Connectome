"""Learn continuous signed effect of a direct feedback gain from shared physical practice."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import tt573_motor_practice as T, tt571_consolidation as C
from .tt573_effect_choice import bounds
from .tt4_transfer_trial import _hash, _read, _write

A = T.A
ROOT = Path('artifacts/tt579_effect_servo')
DESIGN = ROOT / 'expanded-design.json'
FIT = ROOT / 'effect-fit.json'
REPORT = ROOT / 'leave-release-out.json'
REF = Path('artifacts/tt576_observed_effect/held-camera.json')
EXPANDED = T.ROOT / 'expanded-protocol.json'
PURE = tuple(range(1, 9))
COMPOUND = tuple(range(9, 13))
OBS_SCALES = np.array([.65, .85, .85])
CX = np.array([0., -.53, .94, 0., -3.85, .3])
SX = np.array([.23, .40, .20, 1.7, 1.2, 2.4])
Q0 = np.array([-.01874, -1.74533, -1.69, 1.58737, -.72029])
SEED = 5790191
RIDGE = .035
STOCK_RIDGE = .16
RISK_MAX = .67
MIN_GAIN = .09


def design():
    p = dict(schema='tt579-supported-continuous-optical-effect-feedback-v2-expanded',
        source=str(EXPANDED), forbidden_tt573_holdout=[q['id'] for q in T.check()['held']],
        commissioning=_hash(ROOT/'design.json'),
        effect='Estimate the signed change in current outward optical flight from actual pure-axis '
               'feedback laws, subtracting the exact physically paired zero law before fitting. '
               'Local bounded smooth kernel over current public ball/body context, quadratic feasible '
               'signed action coordinates. No observed future encoder/action history as a predictor. '
               'The independent physical compound axes do not train the model; leave full releases out.',
        data='Balanced by independent reached receipt, not clips/commands. Native events/incoming/touch '
             'are excluded from features and targets. Use only outward observed packets, real '
             'camera/body/reference state, actually issued continuous controls for effective authority, '
             'and allowed current legal/physical response/next official outcome. Missing flight retained. '
             'Outside a phase that visually closes the first outward segment, do not infer an effect.',
        policy='Use exact incumbent from serve and out of support. From an ordinary public visual/encoder '
               'opportunity learn just one continuous coefficient (zero to full) along a well-supported '
               'physically tested ray. Each actual control recomputes the correction from current ball, '
               'q and reference exactly as the original direct geometry. No trajectory, force, contact '
               'annotation, after-action motion or simulator rollout enters the player. Multiple ray '
               'averaging is excluded by design. The compound directions are held diagnostics only, '
               'not selectable player rays after the commissioning compound forecast missed no-effect.',
        preserve='Physical zero-flight model and adjudicated paid score model separate from optical '
                 'response. Already likely to pay remains untouched. Require local coverage and positive '
                 'conservative estimated distance improvement on a measured paid optical neighborhood. '
                 'The ordinary outcome-unconditioned cohort calibrates the default paid prior separately '
                 'from the deliberately enriched difficult/paid training roots. '
                 'Effect RMS direction and authority diagnose identify, actual trial endpoint awards and '
                 'old paid protection assess usefulness. No reward fabricated for a continuous untried gain.',
        fixed=dict(ridge=RIDGE,stock_ridge=STOCK_RIDGE,risk_max=RISK_MAX,min_gain=MIN_GAIN,
                   pure=PURE,compound=COMPOUND,seed=SEED),
        pins={str(p):_hash(p) for p in (Path(__file__),Path(T.__file__),T.PLAN,A.skill.MODEL,
                                      REF,EXPANDED)})
    p['fixed']['pure']=list(PURE);p['fixed']['compound']=list(COMPOUND)
    if DESIGN.exists():
        if _read(DESIGN)!=p:raise ValueError('The effect-learning design is already sealed')
    else:
        ROOT.mkdir(exist_ok=True)
        _write(DESIGN,p)
    return p


def optic(rows):
    """First observed outward flight, without native touch or official timing."""
    inward=False
    picked=[]
    stale=0
    last_t=None
    for r in rows:
        x=r['x'];t=int(r['t'])
        if x is not None and x[4]<-.85:
            if picked:
                break
            inward=True
        if not inward:
            continue
        if (x is not None and x[4]>.65 and -1.65<x[1]<-.70
                and np.all(np.isfinite(x))):
            if last_t is not None and t<=last_t:
                raise ValueError('Optical clock is not strictly monotone')
            picked.append(x[3:6]);last_t=t;stale=0
            if len(picked)==3:
                break
        elif picked:
            stale+=1
            if stale>3 or (x is not None and x[1]>=-.70):
                break
    if len(picked)<2:
        return None
    return np.median(picked,axis=0)


def cue(cut):
    x,q,ref,u,prev=(np.asarray(cut[k])for k in ('x','q','ref','u','prev'))
    return np.clip(np.r_[1.15*(x-CX)/SX,.78*(q[:5]-Q0)/.42,
        .44*(q[:5]-prev[:5])/.046,.52*(ref[:5]-q[:5])/.085,.42*u[:5]/.58],-4.,4.)


def geometry(x,q):
    body,dyn=T.geometry.body.body()
    center,n,Jp,Jn=T.geometry.geometry(body,q)
    if n@(-np.asarray(x[3:6]))<0:
        n=-n;Jn=-Jn
    up=np.array([0.,0.,1.])-n*n[2]
    up/=max(.10,np.linalg.norm(up))
    G=np.vstack((Jp[1]/.25,Jp[2]/.25,up@Jn,Jp[0]/.25))@dyn
    return center,n,G


def projection(cut,old,rails):
    x,q,ref,u,prev=(np.asarray(cut[k])for k in ('x','q','ref','u','prev'))
    stride,lo,hi=rails
    M=np.column_stack([A.skill.direct(old[k],x,q,ref,stride,lo,hi,u,prev)[:5]-u[:5]
                       for k in ('paired','absolute')])
    U,s,_=np.linalg.svd(M,full_matrices=True)
    rank=int(sum(s>1.e-5))
    return np.eye(5)-U[:,:rank]@U[:,:rank].T


def direction(x,q,P,theta):
    center,n,G=geometry(x,q)
    H=G@P
    d=P@H.T@np.linalg.solve(H@H.T+.12*np.eye(4),theta)
    d*=T.BUDGET/max(1e-8,np.linalg.norm(d))
    gap=float(n@(np.asarray(x[:3])-center))
    gain=float(T.geometry.smooth((.95-gap)/.35)*T.geometry.smooth((gap+.08)/.18))
    return d,gain,G


def current_law(x,q,ref,stride,lo,hi,u,P,k,alpha):
    if not k or alpha<=0. or x is None or not np.all(np.isfinite(x)) or x[4]>=-.70:
        return u
    d,g,_=direction(x,q,P,T.INTENTS[k])
    bounded=A.receipts.rails.limit_signed(u[:5]+d*g,ref[:5],stride[:5],lo[:5],hi[:5])
    result=u.copy()
    # Convex interpolation between two valid control rates in the *current* rails.
    # Do not scale theta before normalization: that would never change the action magnitude.
    result[:5]=bounded if alpha>=1. else u[:5]+alpha*(bounded-u[:5])
    return result


def coordinates(cut,old,rails):
    x,q,ref,u,prev=(np.asarray(cut[k])for k in ('x','q','ref','u','prev'))
    s,lo,hi=rails
    p=projection(cut,old,rails)
    answer=[np.zeros(5)]
    predicted_first=[np.zeros(5)]
    for i in (*PURE,*COMPOUND):
        d,g,_=direction(x,q,p,T.INTENTS[i])
        # Nominal active-envelope, *current feasible* local signature. It doesn't collapse
        # just because this one optical onset arrived immediately before the smooth ramp.
        v=A.receipts.rails.limit_signed(u[:5]+d,ref[:5],s[:5],lo[:5],hi[:5])
        answer.append((v-u[:5])/T.BUDGET)
        v=A.receipts.rails.limit_signed(u[:5]+d*g,ref[:5],s[:5],lo[:5],hi[:5])
        predicted_first.append(v-u[:5])
    return np.asarray(answer), np.asarray(predicted_first), p


def action_features(p):
    p=np.asarray(p)
    return np.concatenate([p,p*p],axis=-1)


def paid(y):return dict(legal=bool(y['legal']),powered=bool(y['powered']),
    won=bool(y['won']),next_legal=y['next_legal'])


def credit(a,b):
    z=float(b['legal'])-float(a['legal'])
    if z or not (a['legal'] and b['legal']):
        return z
    if all(c['powered'] and c['next_legal']is not None for c in (a,b)):
        return .4*(float(b['next_legal'])-float(a['next_legal']))
    return 0.


def material(b):
    if 'command_trace' in b:
        z=b['command_trace']
        if len(z)!=len(b['actual_suffix']) or any(
            a['t']!=p['t'] or a['issued']!=u for a,p,u in zip(z,b['public_suffix'],b['actual_suffix'],strict=True)
        ):
            raise ValueError('Misaligned issued command evidence')
        d=[q['actual_delta'] for q in z]
    else:
        d=[q['actual_delta'] for q in b['primitive_trace']]
    q=np.asarray(d)
    if not len(q):
        return dict(peak=0.,mean=[0.]*5,controls=0)
    return dict(peak=float(np.max(np.abs(q))),mean=np.mean(q,axis=0).tolist(),
                controls=int(np.sum(np.max(np.abs(q),axis=1)>=.025)))


def compile_group(c,files,old,rails):
    if not all(f.exists()for f in files):
        return None
    docs=[_read(f)for f in files]
    first=docs[0]
    if not all(b['case']==c['id'] and b['cut']==first['cut']
               and b['intent_index']==i for i,b in enumerate(docs)):
        raise ValueError('Not a physically matched source group')
    if not first['scorable'] or first['target'] is None:
        return None
    x=cue(first['cut']);motor,early,_=coordinates(first['cut'],old,rails)
    out=[]
    for i,b in enumerate(docs):
        if i and b['primitive_trace']:
            trace=b['primitive_trace'][0]
            # Exact initial physical clamp for completed actual alternatives, not a fit input.
            if np.max(np.abs(np.asarray(trace['actual_delta'])-early[i]))>1.e-9:
                raise ValueError('First physically issued arm direction does not match the public parameterization')
        v=optic(b['public_suffix'])
        m=material(b)
        score=None if b['target'] is None or not b['scorable'] else paid(b['target'])
        out.append(dict(k=i,option=T.NAMES[i],u=motor[i].tolist(),
             v=None if v is None else v.tolist(),issued=m,result=score))
    return dict(id=c['id'],source_group=c.get('group',c.get('stratum',c.get('lesson','ordinary'))),
                eligible='complete',x=x.tolist(),signed_source={str(f):_hash(f)for f in files},options=out)


def input_rows(kind):
    forbidden={r['id']for r in T.check()['held']}
    old=_read(A.skill.MODEL);rails=bounds()
    if kind=='legacy':
        cases=T.check()['practice']
        dest=lambda c,k:T.path(c,k)
    else:
        # Import only to locate already-settled practice files; never run workers here.
        from . import tt573_expanded_course as E
        info=E.check()
        cases=info['practice']
        dest=E.dest
        past={q['card']['id'] for f in A.ROOT.glob('public-online-carried-??.json.gz')
              for q in _read(f)['points']}
        if past & {c[k] for c in cases for k in ('id','parent_id')}:
            raise ValueError('Earlier optical scale and expanded practice share a physical launch')
    rows=[];settled=[]
    for c in cases:
        if c['id'] in forbidden:
            raise ValueError('TT573 held release has entered fitting scope')
        f=[dest(c,k)for k in range(len(T.NAMES))]
        if kind=='expanded' and (E.OUT/f"unreached-{c['index']:03}.json").exists():
            settled.append(dict(id=c['id'],available=False,reason='no_reached_public_cue'))
            continue
        if not all(p.exists() for p in f):
            continue
        q=compile_group(c,f,old,rails)
        if q is not None:
            rows.append(q)
        settled.append(dict(id=c['id'],available=q is not None,
                       reason='settled' if q is not None else 'no_scorable_paired_zero'))
    if len({a['id']for a in rows})!=len(rows):
        raise ValueError('Branches from one release cannot count as several training roots')
    return rows,len(cases),settled


class Regressor:
    """Small weighted closed-form secant model, valid only on a practice-law span."""
    def __init__(self,rows):
        if len(rows)<6:raise ValueError('Too few completed shared public cues')
        self.rows=rows
        self.X=np.asarray([r['x']for r in rows])
        self.baseline=[r['options'][0]for r in rows]
        self.keep0=np.array([r['v']is not None for r in self.baseline])
        self.y0=np.array([r['v']if r['v']is not None else [0.,0.,0.]for r in self.baseline])
        self.pay=np.array([r['result']['legal']for r in self.baseline],float)
        ordinary=np.array([r['source_group']=='ordinary' for r in rows])
        all_prior=(sum(self.pay)+1.25)/(len(rows)+1.7)
        normal_prior=(sum(self.pay[ordinary])+1.25)/(sum(ordinary)+1.7)
        self.risk_shift=float(self.logit(normal_prior)-self.logit(all_prior))if sum(ordinary)>=6 else 0.
        coords=[];targets=[];owners=[]
        goals=[];goals_owner=[]
        for j,row in enumerate(rows):
            opts=row['options'];zero=opts[0]['v']
            g=[v['v']for v in opts if v['v']is not None and v['result']and v['result']['legal']]
            if g:
                goals.append(np.asarray(g));goals_owner.append(j)
            if zero is None:continue
            for h in PURE:
                z=opts[h]
                if z['v']is None or z['issued']['controls']<2:
                    continue
                coords.append(z['u']);targets.append(np.asarray(z['v'])-zero);owners.append(j)
        if len(coords)<12 or not goals:
            raise ValueError('Insufficient actually measured matched delta and paid flight')
        self.U=action_features(coords)
        self.Y=np.asarray(targets)
        self.I=np.asarray(owners)
        count=Counter(owners)
        self.split=np.array([1./count[k]for k in self.I])
        self.G=goals;self.J=np.array(goals_owner)
        p=_read(REF)
        # Earlier disjoint course provides a dimensionally honest readout scale,
        # not the later scorer or a target for a particular received ball.
        cov=np.asarray(p['covariance'])+.075*np.eye(3)
        self.inverse=np.linalg.inv(cov)
        self.scale=np.sqrt(np.diag(cov))
        self.D=np.sqrt(np.mean((self.X[:,None]-self.X[None,:])**2,axis=2))
        np.fill_diagonal(self.D,np.inf)
        self.radius=max(.10,float(np.quantile(self.D.min(axis=1),.90)))
        self.flat=self.slope(np.ones(len(self.X)))

    def weights(self,x,local=True):
        d=np.sqrt(np.mean((self.X-x)**2,axis=1))
        k=max(4,min(13,len(d)-1))
        rad=max(.12,np.sort(d)[k]*.77)
        w=np.exp(-.5*(d/rad)**2)*(d<=2.2*rad) if local else np.ones(len(d))
        return w,d

    @staticmethod
    def logit(p):
        p=np.clip(p,.015,.985)
        return np.log(p/(1.-p))

    def slope(self,w):
        a=w[self.I]*self.split
        wsum=a.sum()
        if wsum<=1.e-9:
            return np.zeros((self.U.shape[1],3))
        a=a/wsum
        R=np.diag(np.r_[np.full(5,RIDGE),np.full(5,RIDGE*2.4)])
        return np.linalg.solve((self.U*a[:,None]).T@self.U+R,(self.U*a[:,None]).T@self.Y)

    def state(self,x,local=True):
        w,d=self.weights(x,local)
        visible=w*self.keep0
        vtotal=sum(visible)
        if vtotal<=1.e-7:
            return None
        base=np.average(self.y0,axis=0,weights=visible)
        r=self.X-x
        D=r[visible>0]
        v=visible[visible>0];v=v/sum(v)
        e=self.y0[visible>0]-base
        beta=np.linalg.solve((D*v[:,None]).T@D+STOCK_RIDGE*np.eye(D.shape[1]),(D*v[:,None]).T@e)
        # Query-centered intercept regularized toward the nearby physically issued stock outputs.
        base=base-np.average(D,axis=0,weights=v)@beta
        means=np.array([g.mean(axis=0) for g in self.G])
        if sum(w[self.J])<=1.e-7:
            return None
        goal=np.average(means,axis=0,weights=w[self.J])
        # Labels indicating stock competence come from actual zero-law receipts only,
        # never the set of handpicked better nonzero options.
        posterior=(float(w@self.pay)+1.25)/(sum(w)+1.7)
        risk=float(1./(1.+np.exp(-self.logit(posterior)-self.risk_shift)))
        eff=float(sum(w)**2/max(1.e-9,sum(w*w)))
        valid=bool(eff>=5 and min(d)<=1.65*self.radius)
        local_slope=self.slope(w) if local else self.flat
        # Pool versus local disagreement penalizes spurious tiny improvement.
        return dict(base=base,goal=goal,risk=risk,effective=eff,nearest=float(min(d)),
                    valid=valid,slope=local_slope,global_slope=self.flat)

    def improvement(self,v,now):
        a=now['base']-now['goal'];u=a+v
        return float(a@self.inverse@a-u@self.inverse@u)

    def infer(self,ctx,u,continuum,local=True,protect=True):
        z=self.state(ctx,local)
        raw=np.zeros((len(T.NAMES),3));values=np.zeros(len(T.NAMES));choice=0;gain=0.;best=0.
        if z is None:
            return choice,gain,dict(values=values.tolist(),effect=raw.tolist(),available=False)
        raw=action_features(u)@z['slope']
        a=z['base']-z['goal']
        candidates={}
        for k in PURE:
            p=u[k]
            if np.linalg.norm(p)<.12:
                continue
            candidates[k]=[(1.,self.improvement(raw[k],z))]
            if continuum:
                q=action_features(p)
                v1=q[:5]@z['slope'][:5]
                v2=q[5:]@z['slope'][5:]
                # Loss on a single bounded gain ray is quartic; examine its real stationary
                # gains and the endpoint, not a sequence of simulated actions.
                B=self.inverse
                pol=np.array([4*v2@B@v2,6*v1@B@v2,2*v1@B@v1+4*a@B@v2,2*a@B@v1])
                ix=np.flatnonzero(np.abs(pol)>1.e-10)
                for root in np.roots(pol[ix[0]:]) if len(ix) else ():
                    if abs(root.imag)<1.e-8 and .12<=float(root.real)<1.:
                        h=float(root.real)
                        candidates[k].append((h,self.improvement(v1*h+v2*h*h,z)))
        for k,possible in candidates.items():
            for h,b in possible:
                v=action_features(u[k]*h)
                # Direction is learned from true delta; risk tax prevents an attractive
                # geometry from becoming an automatic replacement for established TT553.
                miss=v@(z['slope']-z['global_slope'])
                tax=.18*float(np.sqrt(miss@self.inverse@miss))+.08*h*h
                score=b-tax
                values[k]=max(values[k],score)
                allowed=z['valid'] and (not protect or z['risk']<=RISK_MAX)
                if allowed and score>max(best,MIN_GAIN):
                    choice=k;gain=h;best=score
        return choice,gain,dict(values=values.tolist(),effect=raw.tolist(),available=z['valid'],
                      risk=z['risk'],nearest=z['nearest'],effective=z['effective'],
                      prior_stock=z['base'].tolist(),paid_reference=z['goal'].tolist(),predicted=best,
                      proposal=None if not choice else (action_features(u[choice]*gain)@z['slope']).tolist())


def metric(owned):
    if not owned:
        return None
    if not any(len(v) for v in owned.values()):
        return None
    ans={}
    for alt in ('local','pooled','zero'):
        per=[]
        for a in owned.values():
            if not a:continue
            d=[np.asarray(t['actual'])-np.asarray(t[alt])for t in a]
            per.append(np.mean(np.square(np.array(d)/OBS_SCALES)))
        ans[alt]=float(np.sqrt(np.mean(per)))
    return ans


def evaluate(rows):
    result=[];axes={};compound={}
    stats=Counter()
    for i,r in enumerate(rows):
        s=Regressor(rows[:i]+rows[i+1:])
        ctx=np.asarray(r['x']);coords=np.asarray([z['u']for z in r['options']]);obs=r['options'];z=obs[0]
        a,b,d=s.infer(ctx,coords,False);g,h,m=s.infer(ctx,coords,True)
        pool,_,e=s.infer(ctx,coords,False,local=False)
        extrap=np.asarray(d['effect']);pooled=np.asarray(e['effect'])
        one=[];two=[]
        for k,t in enumerate(obs):
            if not k or z['v']is None or t['v']is None or t['issued']['controls']<2:
                continue
            g0=np.asarray(t['v'])-z['v']
            ob=dict(k=k,actual=g0.tolist(),local=extrap[k].tolist(),pooled=pooled[k].tolist(),zero=[0.]*3,
                dot_local=float(g0@extrap[k]),dot_pooled=float(g0@pooled[k]))
            (one if k in PURE else two).append(ob)
        axes[r['id']]=one;compound[r['id']]=two
        statuses={}
        for kind,k in [('local',a),('pooled',pool),('stock',0)]:
            current=obs[k]['result']
            res=None if current is None else credit(z['result'],current)
            statuses[kind]=dict(k=k,score=current,delta=res)
            if current is None:
                stats[kind+'_unscoreable']+=1
            else:
                stats[kind+'_paid']+=current['legal'];stats[kind+'_powered']+=current['powered']
                stats[kind+'_rescues']+=current['legal']and not z['result']['legal']
                stats[kind+'_paid_losses']+=z['result']['legal']and not current['legal']
                stats[kind+'_positive']+=res>0;stats[kind+'_negative']+=res<0
        status=dict(root=r['id'],source_group=r['source_group'],stock_has_camera=z['v']is not None,
             settled_pure=len(one),settled_compound=len(two),roles=statuses,risk=d.get('risk'),
             local_available=d['available'],continuum=dict(k=g,alpha=h,prediction=m.get('predicted',0.),
                                                          optical_change=m.get('proposal')))
        p=np.asarray([v['u']for v in obs if v['k']in PURE and v['issued']['controls']>=2],float)
        q=np.asarray([v['actual']for v in one],float)
        if p.ndim==2 and len(p)>1:status['signed_span']=np.linalg.svd(p,compute_uv=False).tolist()
        if q.ndim==2 and len(q)>1:status['visible_effect_span']=np.linalg.svd(q,compute_uv=False).tolist()
        result.append(status)
    return dict(rows=result,counts=dict(stats),pure_rmse=metric(axes),compound_rmse=metric(compound),
              held_pairs=dict(pure=axes,compound=compound),
              prediction_scope='Discrete held axis endpoints are factual physically scored. Continuum is '
                               'a gain proposal only, never credited or treated as an actual scored ball.')


def fit(kind):
    design()
    rows,n,settled=input_rows(kind)
    if len(rows)<7:
        print('TT579 waiting for at least seven complete paired roots',len(rows),'/',n,flush=True)
        return
    result=evaluate(rows)
    source=T.PLAN if kind=='legacy' else EXPANDED
    full=kind=='expanded' and len(settled)==n
    header=dict(design=_hash(DESIGN),source_protocol=_hash(source),kind=kind,
                complete_roots=len(rows),admitted_roots=n,final=full,
                root_ids=[r['id'] for r in rows],finished_roots=len(settled),availability=settled)
    f=FIT if full else ROOT/(f'{kind}-partial.json')
    _write(f,dict(**header,fit_rows=rows))
    dest=REPORT if full else ROOT/(f'{kind}-diagnostic.json')
    _write(dest,dict(**header,model=_hash(f),**result))
    print('TT579 effect measure',len(rows),'/',n,kind,result['counts'],
          'pure',result['pure_rmse'],'withheld compound',result['compound_rmse'],flush=True)


def load():
    q=_read(FIT)
    if q['design']!=_hash(DESIGN) or not q['final'] or q['source_protocol']!=_hash(EXPANDED):
        raise ValueError('Public direct learner requires the frozen complete expanded practice')
    return Regressor(q['fit_rows'])


class Player:
    """Direct current gain correction around actual TT553, with no future motor queue."""
    def __init__(self,model):
        self.base=A.skill.P.Player('learned')
        self.clock=A.phase_player() if model is not None else None
        self.old=_read(A.skill.MODEL)if model is not None else None
        self.model=model;self.armed=True;self.prev=None
        self.k=0;self.alpha=0.;self.P=None;self.extra_cpu=0.
        self.tick=0;self.windows=[];self.changed=0

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.model is None:return u
        now=process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:
            self.armed=True;self.k=0;self.alpha=0.
        if self.armed and x is not None and x[4]<-.85 and -1.63<x[1]<-.48 and self.clock.prior.age==0:
            cut=dict(x=x,q=q,ref=ref,u=u,prev=q if self.prev is None else self.prev)
            coord,_,self.P=coordinates(cut,self.old,(stride,lo,hi))
            self.k,self.alpha,v=self.model.infer(cue(cut),coord,True)
            self.armed=False
            self.windows.append(dict(t=self.tick,option=self.k,gain=self.alpha,
                                     diagnostic={k:d for k,d in v.items()if k not in ('effect','values')}))
        out=current_law(x,q,ref,stride,lo,hi,u,self.P,self.k,self.alpha)
        self.changed+=int(np.max(np.abs(out-u))>=.025)
        self.prev=np.asarray(q).copy();self.tick+=1;self.extra_cpu+=process_time()-now
        return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('task',choices=('seal','legacy','expanded'))
    q=a.parse_args()
    design()if q.task=='seal'else fit(q.task)
