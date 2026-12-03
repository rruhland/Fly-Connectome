"""Integrate the TT453 direct muscle memory with the replicated TT444 player."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt448_checkpoint_continuation as lead, tt453_transfer as familiar
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import return_reward, rally_outcomes

b=lead.b;G,C,MP=lead.G,lead.C,lead.MP
ROOT=Path('artifacts/tt455_memory_integration')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'earned-retention.json.gz'
N={'practice':18,'held':15}
ROLES={'practice':('incumbent','memory'),'held':('incumbent','memory','protected')}
WIDTH={'compact':.18,'bridge':.24,'outer':.30}
SEED=4551203
MOTION=.020


def draw(card,leg):
    v=np.array(C.central_draw(card,leg))
    v[0]*=WIDTH[card['width_band']]/.13
    return tuple(v)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('A previous motor asset changed')
        return p
    pool=C.mixed.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    paths=set(G.manifests(before=455))
    for folder in Path('artifacts').glob('tt4[345][0-9]_*'):
        paths.update(folder.glob('*plan.json'));paths.update(folder.glob('**/protocol.json'))
    for f in paths:
        for x in G.fresh.records(_read(f)):
            i=x.get('id',x.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(x[k] for k in ('seed','reply_seed') if isinstance(x.get(k),int))
    for src in familiar.paid.SOURCES:
        for z in _read(src)['cards']:deny.add(z['id'])
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    reserved={fp(i) for i in deny if i in raw};eligible=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16!=11 or fp(i) in reserved:continue
        reserved.add(fp(i));eligible.append(i)
    rng=np.random.default_rng(SEED);rng.shuffle(eligible)
    def rs():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    decks={};ROOT.mkdir(parents=True,exist_ok=True);at=0
    for s,n in N.items():
        take=[]
        for k in WIDTH:
            cards=[dict(pool.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs(),width_band=k)
                   for j,i in enumerate(eligible[at:at+32])]
            at+=32;cards.sort(key=lambda c:draw(c,0)[0])
            chunks=np.array_split(np.arange(len(cards)),n//len(WIDTH))
            take.extend(cards[int(rng.choice(q))] for q in chunks)
        rng.shuffle(take);take=[dict(c,index=i) for i,c in enumerate(take)]
        decks[s]=dict(assessment=take,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in take},cap=G.CAP)
        _write(ROOT/f'{s}-plan.json',decks[s])
    fixed=(Path(__file__),Path(__file__).with_name('tt_rally_credit.py'),Path(familiar.__file__),Path(familiar.paid.__file__),Path(lead.__file__),Path(b.__file__),
           familiar.ROOT/'practice-15627.json',familiar.ROOT/'paid-practice-15627.json',*familiar.paid.SOURCES,
           lead.ENTRY,lead.PLAN,b.BASE,b.SOURCE,familiar.paid.reach.optical.board.MAP,C.core.ATLAS,G.FEEDS,G.COURSE.OPTIC,
           *(ROOT/f'{s}-plan.json' for s in N))
    p=dict(schema='tt455-protect-earned-skill-while-integrating-tested-muscle-memory',seed=SEED,roles={s:list(r) for s,r in ROLES.items()},
           pins={str(f):_hash(f) for f in fixed},decks=decks,width_requested_m=WIDTH,
           design='Use the exact independently replicated TT444 cold player. Independently graded physical opponent requests '
                  'vary only original central x span to ±.18/.24/.30m. Ranges overlap; measured actual width is separate. '
                  'Use unchanged native powered far solving, no replacement of missing deliveries.',
           muscle='Use the physically demonstrated TT453 memory-only law unchanged (same memory, blade-distance aperture, '
                  'authority, distinct-source index). No early reach helper, supplied intercept or current physical result. '
                  'Until the cue where that law would first change the real direct rate, the incumbent is intact. '
                  'Every successful old action remains available throughout play, including recovery.',
           reward='Each actually received legal arm return earns +1, including one that wins when the opponent misses. '
                  'An actual arm fault earns zero; no fed ball supplies no label. Actual powered replies and opponent misses '
                  'are separate outcome counts and an unanswered legal winner is never a regression in the protective learner.',
           acquisition='One independently physically played alternate on the first materially supported receipt in each complete '
                       'practice point, with unchanged TT444 on a separate independently played matched start. No other '
                       'receives changed in practice. Learn only from actual matched signed-prefix and physical ball pairs and '
                       'unselected actual paid/failure cues of the incumbent. Retain all absent or no-proposal games.',
           held='All fifteen new complete points for unchanged TT444, same memory without the guard and protected memory. '
                'Each role may invoke eligible later actual strokes. Held enrollment precedes the new real evidence. '
                'Score median, zero-return games, all delivered-playable opening failures, and exact losses separately '
                'from no opening feed and later changes caused by differently played balls.')
    _write(PLAN,p);print('TT455 sealed',[(s,[(c['id'],c['width_band']) for c in d['assessment']]) for s,d in decks.items()],flush=True)
    return p


class Muscle:
    def __init__(self):
        k,u,g=familiar.paid.corpus(); _,param=familiar.acquired()
        self.radius=float(param[0]);self.act=familiar.paid.feedback(k,u,g,*param)
        self.mapper=familiar.paid.reach.optical.mapper()
    def candidate(self,x,q,ref,u,stride,lo,hi):
        if x is None or x[4]>=-.6:return u,None
        blade=self.mapper.predict(q)[0]
        if np.linalg.norm(x[:3]-blade[:3])>=self.radius:return u,None
        v=self.act(np.zeros(5),x,q,ref,u,stride,lo,hi)
        if np.max(np.abs(v-u))<=MOTION:return v,None
        # Encode the observed body-relative state and actual available immediate change.
        # This is the same inference call that would supply one real command, not a rollout.
        key=np.r_[familiar.paid.state(x,q,blade),.43*(v[:5]-u[:5])/.35]
        return v,key


def dist(X,k):return np.linalg.norm(np.asarray(X)-k,axis=-1)/np.sqrt(len(k))


def value(z):return return_reward(z['paid'])


class Guard:
    def __init__(self,m):
        self.old=m['ordinary'];self.pair=m['paired'];self.r=m['radius']
    def decide(self,k,mode):
        basis=[z for z in self.old if z['mode']==mode]
        exact=[z for z in self.pair if z['mode']==mode]
        pos=[float(dist(z['key'],k)) for z in basis if z['paid']]
        neg=[float(dist(z['key'],k)) for z in basis if not z['paid']]
        pos0=min(pos,default=10.);neg0=min(neg,default=10.)
        protection=pos0<.88*self.r and pos0<=neg0+.08*self.r
        gains=[(float(dist(z['key'],k)),z['id']) for z in exact if value(z['memory'])>value(z['base'])]
        losses=[float(dist(z['key'],k)) for z in exact if value(z['memory'])<value(z['base'])]
        good=min((x for x,_ in gains),default=10.);loss=min(losses,default=10.)
        n=len({i for d,i in gains if d<self.r})
        use=bool(good<self.r and good+.09*self.r<loss and (n>=2 or not protection))
        return use,dict(approved=use,old_action_legal_guard=bool(protection),closest_paid=pos0,closest_failed=neg0,
                       nearest_gain=good,nearest_loss=loss,distinct_nearby_actual_gains=n)


def point(world,c,shot,default,muscle,stage,role,guard):
    a,res=world;cam,rig,stride,lo,hi=res
    a.launch(shot,card=c);a.partner.reset(seed=c['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    w=np.asarray(_read(b.BASE)['weights']).reshape(b.old.course.SHAPE)
    motor=b.old.course.old.Feedback(w.copy());ref=motor.home.copy()
    credit=b.Credit(None,False);started=process_time();first=None;current=None;controls=[];sensor=[]
    for t in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        n=credit.next_index()
        if not motor.latched and b.old.course.old.can_latch(x):
            if n in credit.pending:current=n
            elif n>credit.last_attempt:
                k=b.local.key(x,q,ref,motor.prev_q)
                ok=np.all(np.where(b.MENU>0,(hi-ref)[:5],np.where(b.MENU<0,(ref-lo)[:5],.1))>.012,axis=1)
                j=default.choose(k,ok,None,False)[0] if b.old.course.old.family(x)>.40 else 0
                if credit.open(t,k,j,dict(memory_choice=False,muscle_key=None,recognition_clock=None,ordinary_latch=True)):
                    current=n
            else:current=None
        if current not in credit.pending:current=None
        z=credit.pending.get(current)
        motor.w=w.copy()
        if z:motor.w[:3]+=b.MENU[z['option']]
        u,_,phase=motor.command(x,q,ref,stride,lo,hi)
        v,key=muscle.candidate(x,q,ref,u,stride,lo,hi)
        if z is None and key is not None and n>credit.last_attempt:
            late=b.local.key(x,q,ref,motor.prev_q)
            if credit.open(t,late,0,dict(memory_choice=False,muscle_key=None,recognition_clock=None,ordinary_latch=False)):
                current=n;z=credit.pending[current]
        if z is not None and key is not None:
            m=z['decision']
            if m['recognition_clock'] is None:
                m.update(recognition_clock=t,muscle_key=key.tolist())
                if stage=='practice' and first is None:
                    first=dict(t=t,slot=current,key=key.tolist(),mode=z['option'],prefix=digest_json(controls),
                               packet=dict(camera=x.tolist(),encoder=q.tolist(),reference=ref.tolist(),
                                           baseline_signed=u.tolist(),candidate_signed=v.tolist()))
                    m['memory_choice']=role=='memory'
                elif stage=='held':
                    if role=='memory':m['memory_choice']=True
                    elif role=='protected':
                        yes,trace=guard.decide(key,z['option']);m['memory_choice']=yes;m['guard']=trace
        actual=(v if z is not None and z['decision']['memory_choice'] and x is not None and x[4]<-.6 else u)
        credit.observe(t,x,float(np.max(np.abs(actual-u))),current)
        controls.append(actual.tolist())
        sensor.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist(),phase])
        tr=a.exchange(actual,MP.FAR_COMMAND);ref=np.clip(ref+actual*stride,lo,hi)
        for ev in tr[-1]['events']:
            if ev['kind']=='legal_return':credit.event(t,int(ev['side']))
        if tr[2] or tr[3]:break
    credit.end(t);e=a.events;place=a.point_placements();by={x['leg']+1:x for x in place['delivered']}
    public_outcomes={z['public_index']:z for z in rally_outcomes(e)}
    if set(public_outcomes)!=set(by):raise ValueError('Public receipts disagree with native delivery counts')
    for z in credit.finished:
        k=z['public_index'];o=by.get(k)
        if bool(o)!=z['credited'] or o and (bool(o['near_landed'])!=z['legal'] or bool(o['near_landed'] and k+1 in by)!=z['powered']):
            raise ValueError('Causal public score events could not identify actual receipt')
        z['native_input_audit']=C.mixed.h.arrival(e,o) if o else None
        z['native_contact_audit']=bool(o and o['near_contact'])
        observed=public_outcomes.get(k)
        if observed and (observed['legal']!=z['legal'] or observed['powered']!=z['powered']):
            raise ValueError('Chosen physical outcome diverged from the public scorer')
        z['won_on_return']=bool(observed and observed['won_on_return'])
        z['legal_reward']=return_reward(z['legal'],received=bool(observed and observed['reward'] is not None))
    term=next((x['kind'] for x in reversed(e) if x['kind'] in ('point','timeout','let')),None)
    score=MP.audit(e,opening_side=1)
    if term is None or score['learner']!=sum(p['near_landed'] for p in by.values()) or score['opponent']!=len(by):
        raise ValueError('Incomplete native point')
    if any(o['target']!=list(draw(c,o['leg'])) for o in place['requested']):
        raise ValueError('Changed legal physical opponent request')
    return dict(id=c['id'],width_band=c['width_band'],terminal=term,score=score,placements=place,events=e,actions=controls,
                public_outcomes=list(public_outcomes.values()),
                evidence=credit.finished,probe=first,tt386=dict(sensor=sensor),cpu_s=process_time()-started)


def path(s,r):return ROOT/f'{s}-{r}.json.gz'


def pair(ref,challenger):
    a,b0=ref['probe'],challenger['probe']
    if a!=b0:raise ValueError('First changed action resulted from different actual prelude')
    if a is None:
        if ref['actions']!=challenger['actions'] or digest_json(ref['events'])!=digest_json(challenger['events']):
            raise ValueError('Unproposed correction changed native play')
        return None
    k=a['slot'];x,y=[next(z for z in r['evidence'] if z['public_index']==k) for r in (ref,challenger)]
    if x['native_input_audit']!=y['native_input_audit'] or x['credited']!=y['credited']:
        raise ValueError('Matched action proposal did not retain the same actual far receipt')
    if not x['credited'] or x['legal_reward'] is None or y['legal_reward'] is None:return None
    def score(v):return dict(paid=v['legal'],reward=v['legal_reward'],powered=v['powered'],
                             won_on_return=v['won_on_return'],contact=v['native_contact_audit'])
    return dict(id=ref['id'],mode=a['mode'],leg=k-1,key=a['key'],arrival=x['native_input_audit'],prefix=a['prefix'],
                width=ref['width_band'],base=score(x),memory=score(y),signed_change=y['peak_actual_change'])


def fit():
    p=seal();files=[path('practice',r) for r in ROLES['practice']];sha=[_hash(f) for f in files]
    if BANK.exists():
        m=_read(BANK)
        if m['protocol']!=_hash(PLAN) or m['physical_tapes']!=sha:raise ValueError('Changed actual correction evidence')
        return m
    left,right=map(_read,files);expected=[c['id'] for c in p['decks']['practice']['assessment']]
    if any(x['protocol']!=_hash(PLAN) or [r['id'] for r in x['rows']]!=expected for x in (left,right)):
        raise ValueError('No fit until all earlier independent practice ends')
    bank=[];matched=[];absent=[];no_motion=[]
    for a,B in zip(left['rows'],right['rows'],strict=True):
        x=pair(a,B)
        if x is None:absent.append(a['id'])
        elif x['signed_change']>MOTION:matched.append(x)
        else:no_motion.append(x)
        for z in a['evidence']:
            f=z['decision']['muscle_key']
            if z['credited'] and f is not None and z['legal_reward'] is not None:
                bank.append(dict(id=a['id'],leg=z['public_index']-1,key=f,mode=z['option'],paid=z['legal'],
                                 reward=z['legal_reward'],powered=z['powered'],won_on_return=z['won_on_return']))
    near=[]
    for z in bank:
        K=[r['key'] for r in bank if r['id']!=z['id'] and r['mode']==z['mode']]
        if K:near.append(float(np.min(dist(K,z['key']))))
    radius=float(np.clip(1.40*np.quantile(near,.76),.25,.90)) if near else .25
    m=dict(protocol=_hash(PLAN),physical_tapes=sha,radius=radius,ordinary=bank,paired=matched,no_shared_probe=absent,
           no_actual_change=no_motion,gains=[q['id'] for q in matched if value(q['memory'])>value(q['base'])],
           losses=[q['id'] for q in matched if value(q['memory'])<value(q['base'])])
    _write(BANK,m);print('TT455 retained evidence',len(bank),len(matched),m['gains'],m['losses'],flush=True);return m


def run(stage,role):
    p=seal();deck=p['decks'][stage];f=path(stage,role)
    guard=Guard(fit()) if role=='protected' else None
    identity=_hash(BANK) if guard else None; d=_read(f) if f.exists() else dict(protocol=_hash(PLAN),guard=identity,rows=[])
    if d['protocol']!=_hash(PLAN) or d['guard']!=identity or [r['id'] for r in d['rows']]!=[c['id'] for c in deck['assessment'][:len(d['rows'])]]:
        raise ValueError('Changed already-invoked controller or complete point assignment')
    if len(d['rows'])==N[stage]:return d
    ref=lead.incumbent();m=Muscle()
    with b.world() as world,patch.object(C.core,'draw',draw):
        for c in deck['assessment'][len(d['rows']):]:
            r=point(world,c,deck['shots'][str(c['id'])],ref,m,stage,role,guard)
            d['rows'].append(r);_write(f,d)
            print('TT455',stage,role,len(d['rows']),c['id'],c['width_band'],r['score']['learner'],r['score']['opponent'],
                  [(z['public_index'],z['option'],z['legal'],z['powered']) for z in r['evidence'] if z['peak_actual_change']>MOTION],flush=True)
    return d


if __name__=='__main__':
    ar=ArgumentParser(description=__doc__)
    ar.add_argument('stage',choices=('seal','fit','practice','held'));ar.add_argument('--role',default='incumbent')
    a=ar.parse_args()
    if a.stage in ('seal','fit'):globals()[a.stage]()
    elif a.role in ROLES[a.stage]:run(a.stage,a.role)
    else:raise ValueError('Unassigned role')
