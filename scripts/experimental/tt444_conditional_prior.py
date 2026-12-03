"""Rank live exploratory motor alternatives with a failure-conditional prior, not a policy."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import tt439_branchless_revision as b, tt439_neutral_selection_audit as archived
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt444_conditional_prior')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'ordinary-neutral.json.gz'
C,G,MP=b.C,b.G,b.MP
SEED=4441203
N={'practice':24,'held':12}
ROLES={'practice':('warm','cold'),'held':('frozen','warm','cold')}
LIMIT=.79
POSITIVE_EFFECT=.035
MIN_MASS=.95
OBS_EPS=.01


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('A frozen input/preflight program changed')
        return p
    b.seal(); pool=C.mixed.h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,limits,_=pool.reference.candidate_pool();paths=set(G.manifests(before=444))
    for folder in ('tt435_sequential_effects','tt437_terminal_learning','tt439_branchless_revision','tt441_independent_receives','tt442_task_transport','tt443_feedback_transfer'):
        root=Path('artifacts')/folder
        paths.update(root.glob('*plan.json'));paths.update(root.glob('**/protocol.json'))
    for f in paths:
        for z in G.fresh.records(_read(f)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    def fingerprint(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    used={fingerprint(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16!=1 or fingerprint(i) in used:continue
        ids.append(i);used.add(fingerprint(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(s);return s
    decks={}; ROOT.mkdir(parents=True,exist_ok=True)
    for i,(stage,n) in enumerate(N.items()):
        pool_ids=ids[i*100:(i+1)*100]
        cand=[dict(pool.card(j,'full',k,seed()),opening='random',profile='reach',reply_seed=seed())
              for k,j in enumerate(pool_ids)]
        cand.sort(key=lambda c:b.draw(c,0)[0]);selected=[]
        for ix in np.array_split(np.arange(len(cand)),4):
            group=[cand[int(z)] for z in rng.choice(ix,n//4,replace=False)]
            # Shared preassignment. Six neutral points by repeating a symmetric 1/2 allocation.
            m=0 if stage=='held' else 1+int(len(selected)//(n//4) in (1,2))
            for j,v in enumerate(group):selected.append(dict(v,probe=bool(stage=='practice' and j>=m)))
        rng.shuffle(selected);cards=[dict(c,index=i) for i,c in enumerate(selected)]
        decks[stage]=dict(assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},cap=G.CAP)
        _write(ROOT/f'{stage}-plan.json',decks[stage])
    files=(Path(__file__),Path(b.__file__),Path(archived.__file__),b.PLAN,b.PRIOR,b.BASE,b.SOURCE,*archived.FILES,
           G.COURSE.OPTIC,G.FEEDS,C.core.ATLAS,*(ROOT/f'{k}-plan.json' for k in N))
    p=dict(schema='tt444-conditional-prior-with-common-live-probe-opportunities',pins={str(f):_hash(f) for f in files},
           decks=decks,seed=SEED,phase=dict(support=.40,frozen_neutral_below=LIMIT,distinct_live_power_min=2,min_mass=MIN_MASS,
                                                 minimum_positive_effect=POSITIVE_EFFECT,compare_menu=list(b.NAMES)),
           architecture='Retain the original G5 direct feedback. Warm and cold play every assigned practice point. Six points '
                        'are allocated to neutral before scores; the others each allow exactly one nonzero probe at the first '
                        'supported causal receive below a rule on the same frozen ordinary neutral estimate. The entire prior '
                        'point is standard G5, making actual reachable opportunity physically comparable before treatment. '
                        'After the one probe, leave later receives to G5 and keep all outcomes.',
           neutral='Estimate ordinary centered competence from unselected prior G5 whole games, including early and later pays '
                   'and native faults. Update neutral only from actual practice zero actions before any alternative on that '
                   'point, or from the preassigned neutral practice points. No terminal-only zero-arm evidence belongs here.',
           practice='Warm uses the measured old TT437 terminal cases only to weakly rank feasible nonzero probes. Cold starts '
                    'without such directional observations. Both choose through the same softmax/optimism and learn only '
                    'official past actual outcomes, with a small observed outbound value used during ranking. Every choice keeps '
                    'its assignment probability. No alternative rollout, cue rewind or repeated training point.',
           held='All 12 independent full natural points per role with no exploration, no old terminal prior authority, and no '
                'updates. Trust a particular signed direction only after multiple compatible real live powered uses and a '
                'local positive measured margin over ordinary neutral competence after a cost of disturbing known good actions. '
                'Decide each eligible received ball, not only the opening. Compare frozen endpoints and untouched G5.')
    _write(PLAN,p);print('TT444 sealed',[(s,[(q['id'],q['probe']) for q in d['assessment']]) for s,d in decks.items()],flush=True)
    return p


def bank():
    if BANK.exists():
        a=_read(BANK)
        if a['protocol']!=_hash(PLAN):raise ValueError('A different neutral measurement bank was already loaded')
        return a
    p=seal(); rows=[]; led=[]; old=set()
    for f in archived.FILES:
        p0=_read(f);n=[w for r in p0 for w in archived.correspond(r)]
        led.append(dict(source=str(f),sha256=_hash(f),points=len(p0),registered=len(n)))
        for r in p0:old.add(r['id'])
        rows.extend(dict(release=w['release'],key=w['key'],legal=w['paid'],powered=w['powered'],prior=True) for w in n)
    if old&{c['id'] for d in p['decks'].values() for c in d['assessment']}:
        raise ValueError('Ordinary archive overlaps later complete assessment')
    a=dict(protocol=_hash(PLAN),sources=led,rows=rows);_write(BANK,a)
    return a


def value(z):return .76*z['legal']+.24*z['powered']


def released(key,rows):
    if not rows:return np.empty(0)
    w=b.kernel([r['key'] for r in rows],key)
    _,inv=np.unique([r['release'] for r in rows],return_inverse=True)
    mass=np.bincount(inv,weights=w);w/=np.maximum(1.,mass[inv])
    return w


def ordinary(key,old,live=()):
    # Both types are real ordinary outcomes. At most one effective history per release.
    rows=list(old)+list(live)
    w=released(key,rows);rew=np.asarray([value(x) for x in rows])
    p=np.asarray([x['powered'] for x in rows],float)
    return float((.70*2.+w@rew)/(2.+w.sum())),float((.67*2.+w@p)/(2.+w.sum()))


class Book:
    def __init__(self,context,old_alternatives=(),observations=()):
        self.baseline=list(context);self.earlier=list(old_alternatives)
        self.live=[];self.probes=[]
        for q in observations:self.add(q)
    def add(self,q):
        if q['option']==0 and q['neutral_training']:self.live.append(q)
        elif q['option'] and q['actual_changed']:self.probes.append(q)
    def predicted_effects(self,key,base):
        rows=self.probes;n=len(b.NAMES)
        m=np.zeros(n);adjust=np.zeros(n);earned=np.zeros(n,dtype=int);visible=np.zeros(n)
        for j in range(1,n):
            ss=[q for q in rows if q['option']==j]
            if not ss:continue
            w=released(key,ss); y=np.asarray([value(q)-q['observed_neutral_at_choice'] for q in ss])
            m[j]=w.sum();adjust[j]=(w@y)/(1.15+m[j])
            earned[j]=len({q['release'] for q,v in zip(ss,w,strict=True) if q['powered'] and v>.20})
            vals=np.array([q['flight'] if q['flight'] is not None else np.nan for q in ss]);ind=np.isfinite(vals)
            visible[j]=float(w[ind]@(vals[ind]-.50)/(1.+w[ind].sum()))
        # This protects the measured ordinary action, especially where it has been paying.
        margin=POSITIVE_EFFECT+.052*base
        return adjust,m,earned,visible,margin
    def choose(self,key,feasible,rng,train):
        n0,p0=ordinary(key,self.baseline,self.live)
        q,m,h,v,margin=self.predicted_effects(key,n0)
        traffic=np.zeros(len(b.NAMES))
        p=np.zeros(len(b.NAMES));arm=0
        if train:
            for j in range(1,len(b.NAMES)):
                a=[z for z in self.earlier if z['option']==j]
                if not a:continue
                w=b.kernel([z['key'] for z in a],key)
                traffic[j]=float(w@np.array([value(z) for z in a])/(1.10+w.sum()))
            u=np.flatnonzero(feasible & (np.arange(len(b.NAMES))!=0))
            if len(u):
                rank=q[u]+.60*traffic[u]+.22/np.sqrt(1.+m[u])+.10*v[u]
                weight=np.exp((rank-rank.max())/.17);weight/=weight.sum()
                # Full support protects cold exploration; public RNG is randomized once.
                weight=.84*weight+.16/len(u);p[u]=weight
                arm=int(rng.choice(u,p=weight))
        else:
            support=feasible & (m>=MIN_MASS) & (h>=2) & (q>=margin)
            if np.any(support[1:]):
                arm=int(np.argmax(np.where(support,q+.06*v,-np.inf)))
        return arm,dict(in_live_probe=bool(train),neutral_at_choice=n0,neutral_powered_at_choice=p0,
                        conditional_archive_only=traffic.tolist(),local_live_effect=q.tolist(),local_live_mass=m.tolist(),
                        distinct_live_power=h.tolist(),recorded_selection_probability=None if not train else float(p[arm]),
                        all_probe_probabilities=p.tolist(),risk_hurdle=margin)


def observation_from(z,release):
    m=z['decision']
    return dict(release=release,key=z['key'],option=z['option'],legal=z['legal'],powered=z['powered'],
                flight=z['flight'], neutral_training=m['neutral_training'],
                observed_neutral_at_choice=m['neutral_at_choice'],
                actual_changed=z['peak_actual_change']>OBS_EPS,probe_probability=m.get('recorded_selection_probability'))


class Credit(b.Credit):
    def __init__(self,book,update,release):
        super().__init__(None,False)
        self.book=book;self.enabled=update;self.release=release
    def close(self,t,f,answered):
        super().close(t,f,answered);q=self.finished[-1]
        if self.enabled and q['credited']:self.book.add(observation_from(q,self.release))


def point(env,card,shot,book,role,stage,index):
    a,res=env;cam,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    w=np.array(_read(b.BASE)['weights']).reshape(b.old.course.SHAPE)
    actor=b.old.course.old.Feedback(w.copy());shadow=b.old.course.old.Feedback(w.copy())
    ref=actor.home.copy(); credit=Credit(book,stage=='practice',card['id'])
    rng=np.random.default_rng([SEED,index]);used=False;active=None; start=process_time();actions=[];first_probe=None
    for clk in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,clk,cam.capture() if clk%2==0 else None,q)
        if not actor.latched and b.old.course.old.can_latch(x):
            actor.w=w.copy();active=None
            f=credit.next_index()
            if f in credit.pending:
                actor.w[:3]+=b.MENU[credit.pending[f]['option']];active=f
            elif f>credit.last_attempt and b.old.course.old.family(x)>.40:
                k=b.local.key(x,q,ref,actor.prev_q)
                _,rate=ordinary(k,book.baseline); ok=np.all(np.where(b.MENU>0,(hi-ref)[:5],np.where(b.MENU<0,(ref-lo)[:5],.1))>.012,axis=1)
                pick=bool(stage=='practice' and card['probe'] and not used and rate<LIMIT and np.any(ok[1:]))
                if pick or (stage=='held' and role!='frozen'):
                    j,meta=book.choose(k,ok,rng,pick)
                else:
                    v,p=ordinary(k,book.baseline,book.live)
                    j=0;meta=dict(neutral_at_choice=v,neutral_powered_at_choice=p,in_live_probe=False)
                meta['neutral_training']=bool(stage=='practice' and j==0 and not used)
                meta['ordinary_frozen_powered']=rate
                if credit.open(clk,k,j,meta):
                    actor.w[:3]+=b.MENU[j];active=f
                    if pick:
                        used=True
                        first_probe=dict(clock=clk,public_index=f,physical_prefix=digest_json(actions),key=k.tolist(),
                                         camera=x.tolist(),encoders=q.tolist(),reference=ref.tolist(),option=j)
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        base,_,_=shadow.command(x,q,ref,stride,lo,hi)
        # This readout is only logged for achieved motor-change auditing. There is no second exchange.
        credit.observe(clk,x,float(np.max(np.abs(u-base))),active)
        actions.append(u.tolist());event=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        for e in event[-1]['events']:
            if e['kind']=='legal_return':credit.event(clk,int(e['side']))
        if event[2] or event[3]:break
    credit.end(clk);e=a.events;p=a.point_placements();by={z['leg']+1:z for z in p['delivered']}
    for z in credit.finished:
        i=z['public_index'];native=by.get(i)
        if bool(native)!=z['credited'] or native and (bool(native['near_landed'])!=z['legal']
                   or bool(native['near_landed'] and i+1 in by)!=z['powered']):
            raise ValueError('A nonpublic co-index was needed to account for a native payoff')
        z['native_touch_only_audit']=bool(native and native['near_contact'])
        z['native_arrival_only_audit']=C.mixed.h.arrival(e,native) if native else None
    if any(d['target']!=list(b.draw(card,d['leg'])) for d in p['requested']):
        raise ValueError('Near action changed or supplied a powered opponent target law')
    end=next((v['kind'] for v in reversed(e) if v['kind'] in ('point','timeout','let')),None)
    scores=MP.audit(e,opening_side=1)
    if end is None or scores['opponent']!=len(by) or scores['learner']!=sum(v['near_landed'] for v in by.values()):
        raise ValueError('Missing complete physical point')
    return dict(id=card['id'],state=end,score=scores,chosen=credit.finished,initial_probe=first_probe,
                events=e,placements=p,actions=actions,cpu_s=process_time()-start)


def path(stage,role):return ROOT/f'{stage}-{role}.json.gz'


def recall(role,stage):
    p=seal();past=b.examples()['cases'] if role=='warm' else []
    prev=[]
    if role in ('warm','cold'):
        d=path('practice',role)
        if d.exists():
            q=_read(d)
            if q['protocol']!=_hash(PLAN) or stage=='held' and len(q['rows'])!=N['practice']:
                raise ValueError('No fixed trained memory available')
            for r in q['rows']:
                prev.extend(observation_from(z,r['id']) for z in r['chosen'] if z['credited'])
        elif stage=='held':raise ValueError('No actually learned endpoint')
    return Book(bank()['rows'],past,prev)


def run(stage,role):
    p=seal();d=p['decks'][stage];f=path(stage,role)
    m=_read(f) if f.exists() else dict(protocol=_hash(PLAN),rows=[])
    fixed=0 if role=='frozen' or stage=='practice' else _hash(path('practice',role))
    if len(m['rows'])==0:m['initial_memory']=fixed
    if m['protocol']!=_hash(PLAN) or m['initial_memory']!=fixed or [x['id'] for x in m['rows']]!=[v['id'] for v in d['assessment'][:len(m['rows'])]]:
        raise ValueError('Cannot continue a changed stream')
    if len(m['rows'])==N[stage]:return m
    obj=recall(role,stage)
    with b.world() as world:
        for j,c in enumerate(d['assessment'][len(m['rows']):],len(m['rows'])):
            r=point(world,c,d['shots'][str(c['id'])],obj,role,stage,j)
            m['rows'].append(r);_write(f,m)
            print('TT444',stage,role,j+1,c['id'],r['score']['learner'],r['score']['opponent'],
                  [(v['public_index'],v['option'],v['legal'],v['powered']) for v in r['chosen'] if v['option']],flush=True)
    return m


def complete():
    seal();bank()
    for s,rs in ROLES.items():
        for r in rs:run(s,r)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','all','practice','held'))
    a.add_argument('--role',choices=('frozen','warm','cold'),default='warm')
    q=a.parse_args()
    if q.stage=='seal':seal();bank()
    elif q.stage=='all':complete()
    elif q.role in ROLES[q.stage]:run(q.stage,q.role)
    else:raise ValueError('Unexpected physical role')
