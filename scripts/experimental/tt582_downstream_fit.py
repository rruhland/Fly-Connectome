"""Compare identical direct readouts taught one versus four genuine following requests."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt582_downstream_practice as P
from .tt4_transfer_trial import _read, _write, _hash

ROOT=P.ROOT
MODEL=ROOT/'same_class_fit.json'
REPORT=ROOT/'held-repeat.json'
FIT_PLAN=ROOT/'fit-protocol.json'
PENALTY=.35


def seal():
    P.check()
    old=_read(P.motor.FIT)
    p=dict(schema='tt582-same-current-direct-law-different-future-teaching',
           many=P.N_SEEDS,one=1,pins={str(q):_hash(q)for q in (
               Path(__file__),P.PLAN,P.motor.FIT)},
           train='Same physically realized TT553 vs fixed side-minus direct current law. '
                 'Primary all-same-receipt comparison conditions on both original actual shots paid, '
                 'takes actual repeated downstream own harm and following points. Proportional counterexamples '
                 'at same current cue matter more than nominal outgoing placement.',
           score='Each current legal earns one. The first two genuinely offered later balls may earn '
                 '0.35 each. Genuine own fault on the following receives debits 0.45. Opponent miss '
                 'or unavailable followup supplies neither imaginary fault nor imagined future pay. '
                 'Matched current advantage treated exactly. Fit mean actual paired scoring gain minus '
                 '0.35 mean negative paired delta, or this exact calculation on only the first '
                 'preassigned draw in the matched single-draw fit.',
           same='Both models fit exactly the same current features, identical design shrinkage and support '
                'protection. Current factual legal comparisons used for common protection come from '
                'earlier physically actuated pairs, excluding every repeated-future held release. '
                'All draws for a reached release count as one independent root. No labels from '
                'fitting a simulator or inspecting a current held rollout enter live motor reads. '
                'Use a common set of settled roots for both fits and a common physically resolved '
                'draw denominator for each held policy. Unresolved physics are separately retained.',
           advance='Use actual completed randomized held roots. Open a separate whole-game stage only if '
                   'multidraw prediction outperforms both unchanged and the identically trained '
                   'single-draw predictor on independently tested real downstream credit, does not add '
                   'already-paid losses here, and improves at least one distinct held root over both.')
    if FIT_PLAN.exists():
        if _read(FIT_PLAN)!=p:raise ValueError('Already sealed one-vs-many loss functional')
    else:_write(FIT_PLAN,p)
    return p


def grade(z):
    if z['unresolved'] or not z['outcomes'] or z['cap']:return None
    cur,*nxt=z['outcomes']
    if cur['reward'] is None:
        return None
    next_paid=sum(a['legal']for a in nxt)
    early_own_fault=any(not a['legal']and a['reward']is not None for a in nxt)
    return dict(current=cur['legal'],current_answered=cur['powered'],current_win=cur['won_on_return'],
        next_paid=next_paid,following_own_fault=early_own_fault,real_next_offers=len(nxt),
        visible_final_win=any(a['won_on_return']for a in nxt),
        value=float(cur['legal'])+.35*next_paid-.45*early_own_fault)


def load_rows():
    p=P.check();out=[]
    for q in p['cases']:
        paths={(s,r):P.file(q,r,s)for s in range(P.N_SEEDS)for r in P.ROLES}
        if not all(a.exists()for a in paths.values()):
            continue
        z={k:_read(f)for k,f in paths.items()}
        if any(v['protocol']!=_hash(P.PLAN) or v['id']!=q['id']for v in z.values()):
            raise ValueError('Physical reached case is not the registered common prefix')
        # Request coverage never gets a role-dependent prescreen; count all actual realized
        # incoming near bounces, not hypothetical requested targets or another policy's next ball.
        games=[]
        for s,seed in enumerate(q['futures']):
            options={}
            for r in P.ROLES:
                t=z[s,r];d=t['placements']['delivered'][q['leg']+1:q['leg']+1+P.HORIZON]
                coverage=[dict(x=v['near_bounce']['location'][0],y=v['near_bounce']['location'][1],
                               speed=float(np.linalg.norm(v['near_bounce']['velocity'])))
                          for v in d if v['near_bounce'] is not None]
                options[r]=dict(credit=grade(t),coverage=coverage,source_sha256=_hash(paths[s,r]))
            games.append(dict(seed=seed,options=options))
        out.append(dict(id=q['id'],width=q['width'],phase=q['phase'],lesson=q['lesson'],
                        feature=P.motor.cue(z[0,'stock']['cut']).tolist(),games=games))
    return out


def tvalue(a,b):
    z=b['value']-a['value']
    return z-PENALTY*max(0.,-z)


def basis(f):
    # Low-capacity public interacting cue; no requested or realized next ball is a feature.
    x=np.asarray(f)
    return np.r_[1.,x[:6],.55*x[6:11],.38*x[16:21]]


class Value:
    def __init__(self,model,common):
        self.beta=np.asarray(model['beta']);self.X=np.asarray(model['support'])
        self.same=np.asarray(common['x']);self.values=np.asarray(common['legal'])
        self.radius=float(model['radius'])

    def choose(self,f):
        y=np.asarray(f)
        d=np.sqrt(np.mean((self.X-y)**2,axis=1))
        n=np.sqrt(np.mean((self.same-y)**2,axis=1))
        k=max(.12,float(np.sort(n)[min(11,len(n)-1)])*.69)
        w=np.exp(-.5*(n/k)**2)*(n<=2*k)
        # Safety side information is held fixed across one/many; a sole future
        # draw cannot rewrite what was legally paid on the actual current stroke.
        current=float(w@(self.values[:,1]-self.values[:,0])/(sum(w)+.8))
        expectation=float(self.beta@basis(f))
        choose=min(d)<=self.radius and current>=-.045 and expectation>.0
        return (P.ROLES[1]if choose else P.ROLES[0]),dict(advantage=expectation,
                immediate_delta=current,native_coverage=bool(min(d)<=self.radius),
                closest=float(min(d)),nearby_immediate_effective=float(sum(w)))


def estimate(train,n):
    targets=[];rows=[];gather=[]
    for r in train:
        games=r['games'][:n]
        values=[tvalue(s['options']['stock']['credit'],s['options']['side-minus']['credit'])
                for s in games if all(w['credit'] is not None for w in s['options'].values())]
        if not values:continue
        rows.append(r['feature']);targets.append(float(np.mean(values)))
        gather.append(dict(id=r['id'],value=targets[-1],played_draws=len(values)))
    if len(rows)<12:
        raise ValueError('Insufficient independent awarded own or real following outcomes')
    x=np.stack([basis(v)for v in rows]);y=np.array(targets)
    reg=np.eye(x.shape[1])*2.;reg[0,0]=.65
    b=np.linalg.solve(x.T@x+reg,x.T@y)
    z=np.asarray(rows);d=np.sqrt(np.mean((z[:,None,:]-z[None,:,:])**2,axis=2));np.fill_diagonal(d,np.inf)
    return dict(beta=b.tolist(),support=rows,radius=max(.15,float(np.quantile(d.min(axis=1),.90))*1.65),outcomes=gather)


def physical_common(held):
    p=_read(P.motor.FIT)
    x=[];y=[];ids=[]
    for z in p['fit_rows']:
        if z['id'] in held:continue
        a,b=z['options'][0]['result'],z['options'][P.RAY]['result']
        if a and b:
            x.append(z['x']);y.append([float(a['legal']),float(b['legal'])]);ids.append(z['id'])
    return dict(x=x,legal=y,source_ids=ids)


def metrics(held,choices):
    a=[];coverage=[]
    for q,r in zip(held,choices,strict=True):
        b=[]
        for g in q['games']:
            o=g['options'][r]
            if any(a['credit'] is None for a in g['options'].values()):continue
            b.append(o['credit']);coverage.extend(o['coverage'])
        a.append(b)
    flat=[p for b in a for p in b]
    if not flat:raise ValueError('No actual qualifying target result')
    if coverage:
        c=np.array([[z[s]for s in ('x','y','speed')]for z in coverage])
        span=dict(n=len(c),x=[float(z)for z in (min(c[:,0]),max(c[:,0]))],
                  depth=[float(z)for z in (min(c[:,1]),max(c[:,1]))],
                  speed=[float(z)for z in (min(c[:,2]),max(c[:,2]))])
    else:span=dict(n=0)
    return dict(choices=choices,states_changed=choices.count('side-minus'),physically_complete=len(flat),
                value=sum(q['value']for q in flat),current_paid=sum(q['current']for q in flat),
                next_paid=sum(q['next_paid']for q in flat),
                actual_next_offers=sum(q['real_next_offers']for q in flat),
                current_winners=sum(q['current_win']for q in flat),
                own_followup_faults=sum(q['following_own_fault']for q in flat),
                earned_next_and_two_payments=sum(q['next_paid']>=2 for q in flat),
                coverage=span,values_per_root=[sum(q['value']for q in r)for r in a])


def fit():
    seal();rows=load_rows();p=P.check()
    if len(rows)!=len(p['cases']):
        print('TT582 awaiting settled paired futures',len(rows),'/',len(p['cases']),flush=True)
        return
    a=[q for q in rows if q['phase']=='fit' and all(o['credit']is not None
            for o in q['games'][0]['options'].values())]
    b=[q for q in rows if q['phase']=='held']
    shared=physical_common({q['id']for q in b})
    models={'one':estimate(a,1),'many':estimate(a,P.N_SEEDS)}
    dev={}
    for r in models:
        m=Value(models[r],shared)
        dev[r]=[m.choose(q['feature'])for q in b]
    result={k:metrics(b,[q[0]for q in d])for k,d in dev.items()}
    result['stock']=metrics(b,['stock']*len(b))
    result['all_side_minus']=metrics(b,['side-minus']*len(b))
    ranking=[];prior_ranks={'possible_changes_first_draw_missed':0,'first_draw_sign_disagrees_full':0}
    for r in rows:
        c=r['games']
        g=[tvalue(s['options']['stock']['credit'],s['options']['side-minus']['credit'])for s in c
           if all(w['credit']is not None for w in s['options'].values())]
        if g:
            prior_ranks['possible_changes_first_draw_missed']+=int(g[0]==0 and any(q!=0 for q in g))
            prior_ranks['first_draw_sign_disagrees_full']+=int(np.sign(g[0])!=np.sign(np.mean(g)))
            ranking.append(dict(id=r['id'],phase=r['phase'],by_actual_draw=g,mean=float(np.mean(g))))
    m,s,z=[result[k]for k in ('many','one','stock')]
    ok=(m['value']>max(s['value'],z['value']) and
        m['current_paid']>=max(s['current_paid'],z['current_paid']) and
        m['own_followup_faults']<=min(s['own_followup_faults'],z['own_followup_faults']) and
        any(x>max(y,w)for x,y,w in zip(m['values_per_root'],s['values_per_root'],z['values_per_root'])))
    _write(MODEL,dict(protocol=_hash(FIT_PLAN),models=models,physical_common=shared,held_clear=bool(ok)))
    _write(REPORT,dict(protocol=_hash(P.PLAN),fit=_hash(MODEL),all_rows=rows,decisions=dev,repeated=ranking,
         first_seed_stability=prior_ranks,results=result,opened_full_games=False,held_clear=bool(ok),
         same_scorable_training_roots=[q['id']for q in a]))
    print('TT582 physical held',result,prior_ranks,'eligible old/fresh',ok,flush=True)


class Player:
    def __init__(self,role,stats=None):
        self.base=P.A.skill.P.Player('learned')
        self.role=role;self.value=stats
        self.clock=P.A.phase_player()if role!='stock'else None
        self.old=_read(P.A.skill.MODEL)if role!='stock'else None
        self.windows=[];self.changed=0;self.t=0;self.extra_cpu=0.
        self.prev=None;self.armed=True;self.P=None

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.clock is None:return u
        from time import process_time
        a=process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:
            self.armed=True;self.P=None
        if self.armed and x is not None and x[4]<-.85 and -1.63<x[1]<-.48 and self.clock.prior.age==0:
            self.armed=False
            cut=dict(x=x,q=q,ref=ref,u=u,prev=q if self.prev is None else self.prev)
            role,diag=self.value.choose(P.motor.cue(cut))
            self.windows.append(dict(t=self.t,option=role,**diag))
            if role!=P.ROLES[0]:self.P=P.motor.projection(cut,self.old,(stride,lo,hi))
        send=u if self.P is None else P.motor.current_law(x,q,ref,stride,lo,hi,u,self.P,P.RAY,1.)
        self.changed+=int(np.max(np.abs(send-u))>=.025)
        self.prev=np.asarray(q).copy();self.t+=1;self.extra_cpu+=process_time()-a
        return send


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','fit'))
    q=a.parse_args();globals()[q.stage]()
