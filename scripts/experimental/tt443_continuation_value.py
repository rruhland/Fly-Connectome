"""Learn direct action continuation value from independently redrawn physical replies."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from multiprocessing import Value
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt441_independent_receives as source, tt438_ninth_ball_family as family
from . import tt416_optical_departure as optics
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt443_continuation_value')
PLAN=ROOT/'protocol.json'
ACQ=ROOT/'practice.json.gz'
MODEL=ROOT/'value.json'
T,C,MP,DT=family.T,family.C,family.MP,family.DT
RULE=C.central_draw
SEED=4431203
N=12
DRAWS=3
FOLLOW=2
WIDTH=1.48
ROLES=('immediate','continuation')


def outcome_for(r,leg):
    s=r['placements']['delivered'];v=next((a for a in s if a['leg']==leg),None)
    if v is None:return None
    hit=v['near_contact'];e=r['events']
    dep=next((a for a in e if hit and a['kind']=='separation' and a.get('collider')=='learner_racket' and a['time']>=hit['time']),None)
    return dict(arrival=C.mixed.h.arrival(e,v),near_contact=hit,separation=dep,paid=bool(v['near_landed']),
        power=bool(v['near_landed'] and any(a['leg']==leg+1 for a in s)))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=y for x,y in p['pins'].items()):raise ValueError('Changed sealed actual source or benchmark')
        return p
    prior=_read(source.ACQ)['rows'];deck=_read(source.PLAN)['decks']['practice'];counts=Counter();subjects=[];rng=np.random.default_rng(SEED)
    used=set();denied=set()
    for f in T.G.manifests(before=443):
        for b in T.G.fresh.records(_read(f)):
            k=b.get('id',b.get('release'))
            if isinstance(k,int):denied.add(k)
            used.update(b[h] for h in ('seed','reply_seed') if isinstance(b.get(h),int))
    for k,invitations in _read(family.PLAN)['dockets'].items():
        used.update(b[h] for b in invitations for h in ('request_seed','later_reply_seed'))
    def rs():
        while (j:=int(rng.integers(1,2**30))) in used:continue
        used.add(j);return j
    for slot,(r,c) in enumerate(zip(prior,deck['assessment'],strict=True)):
        if r['baseline']['id']!=c['id']:raise ValueError('Unknown raw historical release')
        denied.add(c['id'])
        for j,s in enumerate(r['receipts']):
            if not s.get('lesson'):continue
            known=s['lesson']['grades'];k=s['leg']
            if not known[0]['power']:continue
            valid=[i for i in range(1,len(known)) if known[i] and known[i]['power']]
            if not valid:continue
            alt=min(valid,key=lambda a:(counts[a],a));counts[alt]+=1
            a,b=(outcome_for(w,k) for w in (r['baseline'],s['alternatives'][str(alt)]))
            if not (a['arrival']==b['arrival']==s['arrival'] and a['separation'] and b['separation'] and a['separation']!=b['separation']):
                raise ValueError('Both positives are not a measured alternate physical outward stroke')
            subjects.append(dict(id=c['id'],slot=slot,receipt=j,leg=k,tick=s['tick'],key=s['key'],action=alt,
                                 original_actual_arrival=s['arrival'],formed=[a,b],reply_seeds=[rs() for _ in range(DRAWS)]))
    if len(subjects)<8 or len(set(q['id'] for q in subjects))<7:raise ValueError('Not enough physically distinct earlier positive contexts')
    pool=C.mixed.h.old.base.low.pool;archive=pool.measured_launches(T.G.FEEDS);_,_,seeds,ban,bounds,_=pool.reference.candidate_pool();used|=seeds;denied|=ban
    fp=lambda i:digest_json({k:v for k,v in pool.rotate(archive[i]).items() if k!='id'});old={fp(i) for i in denied if i in archive};opts=[]
    for i in sorted(pool.eligible(archive,denied,bounds),key=lambda j:pool.rotate(archive[j])['pos_x']):
        if i%16!=9 or fp(i) in old:continue
        opts.append(i);old.add(fp(i))
    test=[int(i) for a in np.array_split(opts,4) for i in rng.choice(a,N//4,replace=False)];rng.shuffle(test)
    cards=[dict(pool.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(test)];held=dict(assessment=cards,shots={str(i):pool.rotate(archive[i]) for i in test})
    paths=(Path(__file__),Path(source.__file__),source.PLAN,source.ACQ,family.prior.SEED_MAP,T.PLAN,T.G.FEEDS,T.G.COURSE.OPTIC,C.core.ATLAS,Path(optics.__file__))
    p=dict(schema='tt443-learn-reply-randomized-downstream-value',source_windows=subjects,held=held,menu=_read(source.PLAN)['menu'],seed=SEED,
           pins={str(f):_hash(f) for f in paths},action_counts=dict(counts),
           practice='Use only already physically paid-and-powered alternative controls on exactly matched independent archival arrivals. '
                    'Choose one available alternate per real cue using action balance only, before any new replies. Recreate the original '
                    'plant, camera and G5 actuation at its actual early cue. Both arms reproduce their own native near strike and subsequent '
                    'separation exactly on three independently seeded new follow-on powers. Only far-leg RNG after the scored hit is changed. '
                    'Keep all non-deliveries and follow the same unmodified direct G5 up to two more actual consecutive powered near returns.',
           readout='Fit the same pre-shot causal camera/body key and same physically attained camera outward plane descriptor for direct '
                   'payout-only and downstream-value rules. Learn action-conditioned achieved optical estimates and locally weight same-state '
                   'physical reward contrasts by confirmed outward variation. No future observation, planner or action candidate rollout '
                   'at deployment. Same default motor G5 and available signed rate coefficients. Pay and real power retention constrain both.',
           assessment='Release-excluded prospective action-choice check on each matched physical panel, no outcomes from its own raw release. '
                      'Only move to paired full native games if downstream adds at least two powered subsequent returns across at least two '
                      'states, without reducing immediate paid and powered counts under the same seeded reply draws. '
                      'Separate 12 fresh central measured launches if allowed, unmodified standard RNG for the whole points, all outcomes retained.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT443 sealed',[(v['id'],v['leg'],v['action']) for v in subjects],'fresh',test,flush=True);return p


CASE=None


def draw(card,leg):
    r=CASE
    if r is not None and leg>r[0]:return RULE(dict(card,reply_seed=r[1]),leg)
    return RULE(card,leg)


def camera_out(rows,tick):
    v=optics.describe([(i['tick'],None if i['camera'] is None else i['camera'][:3]) for i in rows],tick)
    a,b=v['crossings'];shape=None if not a or not b else np.array([a[1]/.20,(a[2]-1.12)/.20,b[1]/.20,(b[2]-1.20)/.25,(b[0]-a[0]-6.)/5.]).tolist()
    return v,shape


def evaluate(w,fork,subject,action):
    a,res=w[:2];cam,rig,stride,lo,hi=res;eye,p,actor=fork.restore(a,rig);ref=p['ref'].copy();clock=p['tick'];actor.one=action;leg=subject['leg']; k=clock
    rows=[];reason='native_cap';tick_limit=min(a.max_steps,clock+425)
    for k in range(clock,tick_limit):
        q,x=(p['q'],p['x']) if k==clock else (a.joints.copy(),None)
        if k!=clock:x=MP.observed(eye,k,cam.capture() if k%2==0 else None,q)
        u,_,_=actor.command(x,q,ref,stride,lo,hi);rows.append(dict(tick=k,camera=None if x is None else x.tolist(),q=q.tolist(),u=u.tolist(),ref=ref.tolist()))
        r=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi);e=r[-1]['events']
        if r[2] or r[3] or any(v['kind']=='point' for v in e):reason='native_point';break
        if any(v['kind']=='legal_return' and v['side']==-1 for v in e) and len(a.point_placements()['delivered'])>leg+FOLLOW+1:
            reason='two_more_powered';break
    e=a.events.copy();y=a.point_placements();z=dict(events=e,placements=y,sensors=rows,end=reason,controls=k-clock+1)
    q0=outcome_for(z,leg);expected=subject['formed'][int(action!=0)]
    req=y['requested']
    if q0 is None or q0['arrival']!=expected['arrival'] or any(digest_json(q0[k])!=digest_json(expected[k]) for k in ('near_contact','separation')):
        raise ValueError(f'Seeding future returns altered the earlier exact arrival or issued motion {subject["id"]}/{leg}/{action}')
    if any(v['target']!=list(draw(y['card'],v['leg'])) for v in req):raise ValueError('Far law substituted a requested target')
    o={r['leg']:r for r in y['delivered']};later=[dict(leg=j,paid=bool(o[j]['near_landed']),powered=bool(o[j]['near_landed'] and j+1 in o),
                                   actual=C.mixed.h.arrival(e,o[j])) for j in range(leg+1,leg+FOLLOW+1) if j in o]
    f0=Counter()
    for j,x0 in enumerate(req):
        h=x0['leg']
        if h<=leg or h in o:continue
        t1=req[j+1]['time_s'] if j+1<len(req) else np.inf
        true=any(v['kind']=='legal_return' and v['side']==1 and x0['time_s']<=v['time']<t1 for v in e)
        f0['eligible_not_delivered' if true else 'no_legal_feed']+=1
    optical,desc=camera_out(rows,clock)
    z.update(current=q0,later=later,powered_later=sum(v['powered'] for v in later),paid_later=sum(v['paid'] for v in later),
             actual_follow_on=[v['actual'] for v in later],optical_outgoing=optical,descriptor=desc,far_status=dict(f0))
    return z


def acquire(w,p):
    global CASE
    d=_read(source.PLAN)['decks']['practice'];r=_read(source.ACQ)['rows'];b=_read(ACQ) if ACQ.exists() else dict(protocol=_hash(PLAN),rows=[])
    expected=p['source_windows'];seen=[z['subject'] for z in b['rows']]
    if b['protocol']!=_hash(PLAN) or seen!=expected[:len(seen)]:raise ValueError('Changed reached-state order')
    saved=None;forks=None
    for q in expected[len(seen):]:
        slot=q['slot'];c=d['assessment'][slot];CASE=None
        if saved!=slot:
            original,f=source.full(w,_read(source.PLAN),c,d['shots'][str(c['id'])],capture=True)
            if digest_json(original['events'])!=digest_json(r[slot]['baseline']['events']) or digest_json(original['controls'])!=digest_json(r[slot]['baseline']['controls']):
                raise ValueError('Archived independently reached direct control changed')
            forks={v['tick']:v['fork'] for v in f};saved=slot
        branch=[];start=process_time();f=forks[q['tick']]
        for seed in q['reply_seeds']:
            CASE=(q['leg'],seed);r0=evaluate(w,f,q,0);r1=evaluate(w,f,q,q['action']);branch.append(dict(seed=seed,zero=r0,alternate=r1))
        CASE=None
        for arm in ('zero','alternate'):
            views=[b[arm]['descriptor'] for b in branch];
            if len({digest_json(v) for v in views})!=1:raise ValueError('The exact outward optical path should precede the random compared later balls')
        b['rows'].append(dict(subject=q,paired_replies=branch,cpu_s=process_time()-start));_write(ACQ,b)
        print('TT443 actual local branches',q['id'],q['leg'],q['action'],[(v['zero']['current']['power'],v['alternate']['current']['power'],
            v['zero']['powered_later'],v['alternate']['powered_later']) for v in branch],flush=True)
    return b


def records(d):
    out=[]
    for w in d['rows']:
        s=w['subject'];r=w['paired_replies'];g={}
        for role in ('zero','alternate'):
            v=[b[role] for b in r]
            g[role]=dict(desc=v[0]['descriptor'],immediate=float(np.mean([float(a['current']['paid'])+.62*float(a['current']['power']) for a in v])),
                paid=sum(a['current']['paid'] for a in v),power=sum(a['current']['power'] for a in v),later=sum(a['powered_later'] for a in v),
                future=float(np.mean([a['powered_later']+.22*a['paid_later'] for a in v])))
        g0,g1=(g[k] for k in ('zero','alternate'));d0,d1=(v['desc'] for v in (g0,g1));obs=None if d0 is None or d1 is None else np.subtract(d1,d0).tolist()
        out.append(dict(id=s['id'],leg=s['leg'],action=s['action'],key=s['key'],delta_immediate=g1['immediate']-g0['immediate'],
            delta_power=g1['power']-g0['power'],delta_future=g1['future']-g0['future'],outgoing_difference=obs,actual=g))
    return out


def choose(k,m,role,allowed=None):
    values={0:0.};action=0;details={};k=np.asarray(k)
    actions=sorted({v['action'] for v in m} if allowed is None else set(allowed)-{0})
    for j in actions:
        r=[a for a in m if a['action']==j];z=np.array([np.linalg.norm(np.asarray(v['key'])-k) for v in r]);w=np.exp(-.5*(z/WIDTH)**2)*np.clip((3.0-z)/1.45,0.,1.)
        if w.sum()<.38:continue
        p=np.array([a['delta_immediate'] for a in r]);f=np.array([a['delta_future'] for a in r]);value=float((w@p)/(.66+w.sum()))
        have=np.array([v['outgoing_difference'] is not None for v in r]);pred=None
        # Forecast only an *achieved* outgoing difference from previously paid optical examples of this co-action.
        # This estimates future score under averaged independent replies, not the opponent's forthcoming RNG.
        if role=='continuation' and np.sum(w[have])>=.23:
            y=np.asarray([v['outgoing_difference'] for v,b in zip(r,have,strict=True) if b]);t=w[have];pred=t@y/t.sum()
            w0=t*np.exp(-.28*np.sum((y-pred)**2,axis=1));value+=.83*float((w0@f[have])/(.75+w0.sum()))
        # Don't prefer a mode that is already known to lose the immediate powered answer in this neighborhood.
        risk=float(w@np.array([a['delta_power']/DRAWS for a in r])/(.66+w.sum()))
        if risk<-.07:value=min(value,0.)
        details[j]=dict(mass=float(w.sum()),expected_value=value,powered_change=risk,learned_outgoing=pred.tolist() if pred is not None else None)
        values[j]=value
    if max(values.values())>.040:action=max(values,key=values.get)
    return action,details


def fit(p,b):
    m=records(b);audit=[];after=Counter();different=0;wins=set()
    for r in m:
        state=np.asarray(r['key']);others=[v for v in m if v['id']!=r['id']];entries={}
        for role in ROLES:
            j,d=choose(state,others,role,(0,r['action']));v=r['actual']['zero' if not j else 'alternate'];entries[role]=dict(action=j,forecast=d,earned=v);after[role+'_pay']+=v['paid'];after[role+'_power']+=v['power'];after[role+'_later']+=v['later']
        a,c0=[entries[k]['earned'] for k in ROLES];different+=entries['immediate']['action']!=entries['continuation']['action']
        if c0['later']>a['later']:wins.add((r['id'],r['leg']))
        audit.append(dict(id=r['id'],leg=r['leg'],roles=entries))
    good=after['continuation_later']>=after['immediate_later']+2 and len(wins)>=2 and after['continuation_pay']>=after['immediate_pay'] and after['continuation_power']>=after['immediate_power']
    d=dict(protocol=_hash(PLAN),actual_practice=_hash(ACQ),rows=m,release_excluded=audit,proved=dict(after),new_choices=different,
           better_states=len(wins),valid_visible=sum(x['outgoing_difference'] is not None for x in m),advance=good)
    if MODEL.exists() and _read(MODEL)!=d:raise ValueError('Reconstructed policy changed after scoring')
    if not MODEL.exists():_write(MODEL,d)
    print('TT443 actual learned release-excluded',d['proved'],'different',different,'visible',d['valid_visible'],'advance',good,flush=True);return d


class Policy(family.Player):
    def __init__(self,weights,menu,m,role):
        super().__init__(weights,menu,None,'empty');self.data=m['rows'];self.target=role
    def command(self,x,q,ref,stride,lo,hi):
        if not self.latched and T.old.can_latch(x):
            self.one,d=choose(family.features(self,x,q,ref),self.data,self.target)
        return super().command(x,q,ref,stride,lo,hi)


def held(w,p,learned):
    d=p['held']
    class Reader(Policy):
        def __init__(self,weights,menu,m,role):super().__init__(weights,menu,m,role)
    for role in ROLES:
        f=ROOT/f'held-{role}.json.gz';prev=_read(f) if f.exists() else dict(protocol=_hash(PLAN),value=_hash(MODEL),rows=[])
        if prev['protocol']!=_hash(PLAN) or prev['value']!=_hash(MODEL) or [z['id'] for z in prev['rows']]!=[c['id'] for c in d['assessment'][:len(prev['rows'])]]:
            raise ValueError('Different native held assignment')
        for c in d['assessment'][len(prev['rows']):]:
            with patch.object(source,'Learner',Reader):r,_=source.full(w,p,c,d['shots'][str(c['id'])],role,learned)
            prev['rows'].append(r);_write(f,prev);print('TT443 whole',role,c['id'],r['score']['learner'],r['score']['opponent'],flush=True)


def report(p,b,m):
    f=Counter();var=[];a=[]
    for w in b['rows']:
        g={}
        for k in ('zero','alternate'):
            r=[z[k] for z in w['paired_replies']];v=[z['powered_later'] for z in r]
            g[k]=dict(native_outcomes=dict(Counter(z['end'] for z in r)),later=v,reply_uniques=len({tuple(z['actual_follow_on']) for z in r}),
                      within_action_spread=max(v)-min(v));
            for y in r:f.update(y['far_status']);a.append(y['end'])
        var.append(dict(id=w['subject']['id'],leg=w['subject']['leg'],roles=g))
    evidence=dict(protocol=_hash(PLAN),factual_native_suffixes=len(a),native_suffix_stops=dict(Counter(a)),far_report=dict(f),
                  fixed_action_reply_variation=var,actual_fit=m['proved'],held_opened=m['advance'])
    if m['advance']:
        out={};keys={}
        for role in ROLES:
            r=_read(ROOT/f'held-{role}.json.gz')['rows']
            if len(r)!=N:raise ValueError('Incomplete native held comparisons')
            c=Counter();x=[];y=[];keys[role]=[]
            for z in r:
                v,k=source.tally(z);c.update(v);keys[role].append(k);x.append(z['score']['learner']);y.append(z['score']['opponent'])
            out[role]=dict(own=x,far=y,pay=sum(x),delivered=sum(y),median=float(np.median(x)),ge5=sum(v>=5 for v in x),ge10=sum(v>=10 for v in x),
                zero=sum(v==0 for v in x),max=max(x),native=dict(c),actions=dict(Counter(a['action'] for z in r for a in z['choices'])))
        match=[]
        for c,a,b in zip(p['held']['assessment'],*(keys[role] for role in ROLES),strict=True):
            match.extend(dict(id=c['id'],leg=k[0],incoming_hash=k[1],immediate=a[k],continuation=b[k]) for k in sorted(a.keys()&b.keys()))
        evidence.update(held=out,actual_matching=match)
    _write(ROOT/'results.json',evidence);print('TT443 complete',evidence['actual_fit'],evidence.get('held'),flush=True)


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('seal','run','report'));s.add_argument('--core',type=int,default=0);s=s.parse_args();p=seal()
    if s.stage=='run':
        T.world_init([s.core],Value('i',0));w=T.WORLD
        with patch.object(C.core,'draw',draw):b=acquire(w,p);m=fit(p,b)
        if m['advance']:held(w,p,m)
        report(p,b,m)
    elif s.stage=='report':report(p,_read(ACQ),_read(MODEL))
