"""Continue actual branchless motor learning from the identical acquired TT444 checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt444_conditional_prior as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

b=t.b; G,C,MP=t.G,t.C,t.MP
ROOT=Path('artifacts/tt448_checkpoint_continuation')
PLAN=ROOT/'protocol.json'
ANCHOR=ROOT/'incumbent-observations.json.gz'
ENTRY=t.ROOT/'endpoint-cold.json.gz'
ENTRY_TAPE=t.path('held','cold')
ENTRY_RESULTS=t.ROOT/'results.json'
SEED=4481203
N={'practice':20,'held':12}
ROLES={'practice':('carried','empty'),'held':('g5','previous','carried','empty')}
LIMIT=.79


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('An acquired checkpoint or frozen asset changed')
        return p
    if _read(ENTRY_RESULTS)['stages']['held']['roles']['cold']['mid']<=_read(ENTRY_RESULTS)['stages']['held']['roles']['frozen']['mid']:
        raise ValueError('TT444 did not earn proceeding with the acquired checkpoint')
    pool=C.mixed.h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,bounds,_=pool.reference.candidate_pool(); paths=set(G.manifests(before=448))
    for n in ('tt435_sequential_effects','tt437_terminal_learning','tt439_branchless_revision',
              'tt441_independent_receives','tt442_task_transport','tt443_continuation_value','tt444_conditional_prior',
              'tt445_optical_footprint','tt446_late_footprint','tt447_continuing_value'):
        p=Path('artifacts')/n
        paths.update(p.glob('*plan.json'));paths.update(p.glob('**/protocol.json'))
    for f in paths:
        for q in G.fresh.records(_read(f)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    used={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16!=8 or fp(i) in used:continue
        ids.append(i);used.add(fp(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def seed():
        while (q:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(q);return q
    ROOT.mkdir(parents=True,exist_ok=True);decks={}
    for j,(stage,n) in enumerate(N.items()):
        cards=[dict(pool.card(i,'full',k,seed()),opening='random',profile='reach',reply_seed=seed())
               for k,i in enumerate(ids[j*100:(j+1)*100])]
        cards.sort(key=lambda q:b.draw(q,0)[0]);new=[]
        for ix in np.array_split(np.arange(len(cards)),4):
            for i,z in enumerate(rng.choice(ix,n//4,replace=False)):
                new.append(dict(cards[int(z)],probe=bool(stage=='practice' and i>0)))
        rng.shuffle(new);new=[dict(q,index=k) for k,q in enumerate(new)]
        decks[stage]=dict(assessment=new,shots={str(v['id']):pool.rotate(raw[v['id']]) for v in new},cap=G.CAP)
        _write(ROOT/f'{stage}-plan.json',decks[stage])
    refs=(Path(__file__),Path(t.__file__),Path(b.__file__),t.PLAN,t.BANK,ENTRY,ENTRY_TAPE,ENTRY_RESULTS,
          t.path('practice','cold'),b.BASE,b.SOURCE,G.FEEDS,G.COURSE.OPTIC,C.core.ATLAS,
          *(ROOT/f'{s}-plan.json' for s in N))
    p=dict(schema='tt448-carried-branchless-revision-from-identical-acquired-checkpoint',seed=SEED,
           checkpoint=_hash(ENTRY),pins={str(q):_hash(q) for q in refs},
           decks=decks,roles={s:list(r) for s,r in ROLES.items()},
           cause='Both learning streams start step-for-step from the exact independently tested TT444 cold-earned readout. '
                 'It keeps issuing all existing actions unless one selected new alternative takes its place on a single actual '
                 'first eligible receive. After that receive, use the old learned controller live for the rest of the point. '
                 'There is no compensatory re-simulation, case ID or rolling back. Four ordinary practice games are assigned '
                 'before scores and all no-probe and wrong attempts remain. Only carried retains old examples for ranking new '
                 'choices; same-incumbent empty learner initially uses none. Both use the same causal context, fitness, '
                 'randomized choice mechanism, exact opportunity gate and actuator rails.',
           memory='Override the incumbent chosen motor direction, never add two residuals. Existing supported nonzero decisions '
                  'remain the default; newly learned gains must be physically earned on distinct releases against the local '
                  'estimated value of the currently selected incumbent action. Conditional prior does not fit old values '
                  'as fresh rewards and cannot authorize a new held action directly. Current actual public own and powered '
                  'reply scores plus optional measured outgoing motion update after the genuine action only.',
           held='Twelve newly assigned complete paired whole points. Original G5, unchanged evaluated TT444 cold endpoint, '
                'carried updated endpoint and same-incumbent empty updated endpoint. The held clock may use earned '
                'alternatives on any later receive; no exploration or update. Verify unchanged-checkpoint replication, '
                'whole-point and zero differences, and true exact opening/later payment gains or losses.')
    _write(PLAN,p);print('TT448 enrolled',[(s,[q['id'] for q in d['assessment']]) for s,d in decks.items()],flush=True)
    return p


def incumbent():
    d=_read(ENTRY)
    base=t.bank()['rows']
    actual=sorted(d['ordinary_live']+d['actually_selected_live'],key=lambda r:0)
    # Retain the exact ordered original traces for arithmetic, not a differently
    # serialized or regrouped approximation of the previously acquired memory.
    original=t.recall('cold','held')
    if d['practice']!=_hash(t.path('practice','cold')) or d['protocol']!=_hash(t.PLAN) or d['ordinary_live']!=original.live or d['actually_selected_live']!=original.probes:
        raise ValueError('The comparison does not start from the actually won TT444 memory')
    return original


def bank():
    if ANCHOR.exists():
        d=_read(ANCHOR)
        if d['protocol']!=_hash(PLAN):raise ValueError('Wrong archived anchor')
        return d['rows']
    old=t.bank()['rows']
    rows=[dict(r,option=0) for r in old]
    r0=_read(ENTRY_TAPE)
    if len(r0['rows'])!=t.N['held']:raise ValueError('Need the complete independently played actual incumbent')
    for p in r0['rows']:
        for x in p['chosen']:
            if x['credited']:
                rows.append(dict(release=p['id'],key=x['key'],option=x['option'],legal=x['legal'],powered=x['powered'],prior=False))
    _write(ANCHOR,dict(protocol=_hash(PLAN),source_sums=[_hash(t.BANK),_hash(ENTRY_TAPE)],rows=rows))
    return rows


def same_expected(x,anchor,j,live=()):
    # Give credit to the motor response that the frozen predecessor actually
    # chooses here. Use whole prior play with no terminal selection.
    R=[r for r in list(anchor)+list(live) if r['option']==j]
    w=t.released(x,R)
    p=np.asarray([r['powered'] for r in R],float); y=np.asarray([t.value(r) for r in R],float)
    a=(1.30*.72+w@y)/(1.30+w.sum());n=(1.30*.70+w@p)/(1.30+w.sum())
    return float(a),float(n)


class Revision:
    def __init__(self,anchor,prior=(),live=()):
        self.anchor=anchor;self.prior=list(prior);self.controls=[];self.steps=[]
        for row in live:self.add(row)
    def add(self,z):
        if z['chosen']==z['default'] and z['unmodified_before_probe']:self.controls.append(dict(z,option=z['chosen']))
        elif z['chosen']!=z['default'] and z['actual_modified']:self.steps.append(z)
    def choose(self,k,ref,ok,rng,train):
        merit,good=same_expected(k,self.anchor,ref,self.controls)
        n=len(b.NAMES); delta=np.zeros(n);info=np.zeros(n);ranks=np.zeros(n);seen=np.zeros(n,np.int32)
        visible=np.zeros(n);probs=np.zeros(n);best=ref
        for j in range(n):
            if j==ref:continue
            S=[s for s in self.steps if s['chosen']==j and s['default']==ref]
            w=t.released(k,S);Y=np.array([t.value(v)-v['baseline_at_choice'] for v in S]); info[j]=w.sum()
            delta[j]=float(w@Y/(.95+w.sum()))
            seen[j]=len({q['release'] for q,w0 in zip(S,w,strict=True) if q['powered'] and w0>.19})
            f=np.array([s['flight'] if s['flight'] is not None else np.nan for s in S]);flag=np.isfinite(f)
            visible[j]=float(w[flag]@(f[flag]-.50)/(1.+w[flag].sum()))
            if train:
                old=[z for z in self.prior if z['option']==j]
                Y0=np.array([t.value(z)-z['observed_neutral_at_choice'] for z in old])
                w0=t.released(k,old);ranks[j]=(w0@Y0)/(1.10+w0.sum())
        danger=.040+.040*merit+(.015 if ref else 0.)
        valid=ok & (np.arange(n)!=ref)
        if train and valid.any():
            i=np.flatnonzero(valid)
            q=delta[i]+.55*ranks[i]+.18/np.sqrt(1.+info[i])+.09*visible[i]
            u=np.exp((q-q.max())/.14);u/=u.sum();probs[i]=.84*u+.16/len(i)
            best=int(rng.choice(i,p=probs[i]))
        elif not train:
            z=valid & (info>=.75) & (seen>=2) & (delta>danger)
            if z.any():best=int(np.argmax(np.where(z,delta+.06*visible,-np.inf)))
        return best,dict(baseline_at_choice=merit,baseline_powered_at_choice=good,live_gains=delta.tolist(),mass=info.tolist(),
              old_exploration_only=ranks.tolist(),required_risk_margin=danger,different_releases_powered=seen.tolist(),
              probability=probs.tolist(),exploring=bool(train))


def observation(z,release):
    return dict(chosen=z['option'],default=z['decision']['default'],release=release,key=z['key'],legal=z['legal'],
                powered=z['powered'],flight=z['flight'],baseline_at_choice=z['decision']['baseline_at_choice'],
                unmodified_before_probe=z['decision']['unmodified_before_probe'],actual_modified=z['peak_actual_change']>.01,
                probability=z['decision'].get('probability'))


class Credit(b.Credit):
    def __init__(self,book,stage,release):
        super().__init__(None,False);self.book=book;self.open_to_update=stage=='practice';self.release=release
    def close(self,t,f,answered):
        super().close(t,f,answered);new=self.finished[-1]
        if self.open_to_update and new['credited']:self.book.add(observation(new,self.release))


def point(world,card,shot,reference,revision,role,stage,index):
    a,res=world;cam,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    w=np.asarray(_read(b.BASE)['weights']).reshape(b.old.course.SHAPE)
    old=b.old.course.old.Feedback(w.copy());actor=b.old.course.old.Feedback(w.copy())
    ref=actor.home.copy();credit=Credit(revision,stage,card['id'])
    rng=np.random.default_rng([SEED,index]);first=None; used=False;active=None;actions=[];started=process_time()
    for k in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,k,cam.capture() if k%2==0 else None,q)
        if not actor.latched and b.old.course.old.can_latch(x):
            old.w=w.copy();actor.w=w.copy();active=None
            f=credit.next_index()
            if f in credit.pending:
                obs=credit.pending[f];old.w[:3]+=b.MENU[obs['decision']['default']]
                actor.w[:3]+=b.MENU[obs['option']];active=f
            elif f>credit.last_attempt and b.old.course.old.family(x)>.40:
                m=b.local.key(x,q,ref,actor.prev_q)
                ok=np.all(np.where(b.MENU>0,(hi-ref)[:5],np.where(b.MENU<0,(ref-lo)[:5],.1))>.012,axis=1)
                latent=0 if role=='g5' else reference.choose(m,ok,None,False)[0]
                expect,power=same_expected(m,revision.anchor,latent)
                new=bool(stage=='practice' and card['probe'] and not used and power<LIMIT and np.any(ok & (np.arange(len(ok))!=latent)))
                if new or (stage=='held' and role in ('carried','empty')):
                    out,info=revision.choose(m,latent,ok,rng,new)
                else:
                    out=latent;info=dict(exploring=False,baseline_at_choice=same_expected(m,revision.anchor,latent,revision.controls)[0])
                info.update(default=latent,unmodified_before_probe=bool(stage=='practice' and not used and out==latent),
                            frozen_reference_earned_power=power)
                if credit.open(k,m,out,info):
                    active=f;old.w[:3]+=b.MENU[latent];actor.w[:3]+=b.MENU[out]
                    if new:
                        used=True
                        first=dict(clock=k,public_index=f,checkpoint=_hash(ENTRY),prefix=digest_json(actions),
                                   camera=x.tolist(),key=m.tolist(),encoders=q.tolist(),ref=ref.tolist(),default=latent,chosen=out)
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        u0,_,_=old.command(x,q,ref,stride,lo,hi)
        credit.observe(k,x,float(np.max(np.abs(u-u0))),active)
        actions.append(u.tolist());z=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        for e in z[-1]['events']:
            if e['kind']=='legal_return':credit.event(k,int(e['side']))
        if z[2] or z[3]:break
    credit.end(k);e=a.events;p=a.point_placements();deliver={z['leg']+1:z for z in p['delivered']}
    for z in credit.finished:
        f=z['public_index'];o=deliver.get(f)
        if bool(o)!=z['credited'] or o and (bool(o['near_landed'])!=z['legal'] or bool(o['near_landed'] and f+1 in deliver)!=z['powered']):
            raise ValueError('Public credit did not match the natural complete physical receipt')
        z['native_audit_hash']=C.mixed.h.arrival(e,o) if o else None
        z['native_audit_touched']=bool(o and o['near_contact'])
    if any(d['target']!=list(b.draw(card,d['leg'])) for d in p['requested']):raise ValueError('Different powered reply law')
    status=next((v['kind'] for v in reversed(e) if v['kind'] in ('point','timeout','let')),None)
    score=MP.audit(e,opening_side=1)
    if status is None or score['opponent']!=len(deliver) or score['learner']!=sum(o['near_landed'] for o in deliver.values()):
        raise ValueError('Incomplete game or illegal synthetic reward')
    return dict(id=card['id'],score=score,terminal=status,actions=actions,events=e,placements=p,
                evidence=credit.finished,probe=first,cpu_s=process_time()-started)


def path(stage,role):return ROOT/f'{stage}-{role}.json.gz'


def reload(stage,role):
    r=_read(ENTRY)
    prior=r['actually_selected_live'] if role=='carried' else []
    prev=[]
    if role in ('carried','empty'):
        f=path('practice',role)
        if f.exists():
            x=_read(f)
            if x['protocol']!=_hash(PLAN) or stage=='held' and len(x['rows'])!=N['practice']:
                raise ValueError('Missing all real chosen course outcomes')
            for g in x['rows']:
                prev.extend(observation(z,g['id']) for z in g['evidence'] if z['credited'])
        elif stage=='held':raise ValueError('No actual completed new training course')
    return Revision(bank(),prior,prev)


def run(stage,role):
    p=seal();deck=p['decks'][stage];f=path(stage,role)
    doc=_read(f) if f.exists() else dict(protocol=_hash(PLAN),checkpoint=_hash(ENTRY),rows=[])
    rev_pinned=_hash(path('practice',role)) if stage=='held' and role in ('carried','empty') else None
    if not doc['rows']:doc['prior_practice']=rev_pinned
    if (doc['protocol']!=_hash(PLAN) or doc['checkpoint']!=_hash(ENTRY) or doc['prior_practice']!=rev_pinned
        or [x['id'] for x in doc['rows']]!=[c['id'] for c in deck['assessment'][:len(doc['rows'])]]):
        raise ValueError('Different actual checkpoint or point order')
    if len(doc['rows'])==N[stage]:return doc
    start=incumbent();rev=reload(stage,role)
    with b.world() as w:
        for j,card in enumerate(deck['assessment'][len(doc['rows']):],len(doc['rows'])):
            x=point(w,card,deck['shots'][str(card['id'])],start,rev,role,stage,j)
            doc['rows'].append(x);_write(f,doc)
            print('TT448',stage,role,j+1,card['id'],x['score']['learner'],x['score']['opponent'],
                  [(z['public_index'],z['decision']['default'],z['option'],z['legal'],z['powered']) for z in x['evidence']
                   if z['option']!=z['decision']['default']],flush=True)
    return doc


def complete():
    seal();bank()
    for s,r in ROLES.items():
        for z in r:run(s,z)


if __name__=='__main__':
    ar=ArgumentParser(description=__doc__)
    ar.add_argument('stage',choices=('seal','all','practice','held'));ar.add_argument('--role',default='carried')
    a=ar.parse_args()
    if a.stage=='seal':seal();bank()
    elif a.stage=='all':complete()
    elif a.role in ROLES[a.stage]:run(a.stage,a.role)
    else:raise ValueError('Role not assigned a physical stream')
