"""Retain an acquired stroke with physically grounded, late-stage action-specific protection."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt448_checkpoint_continuation as lead, tt444_conditional_prior as old
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

b=lead.b;G,C,MP=lead.G,lead.C,lead.MP
ROOT=Path('artifacts/tt451_motor_retention')
PLAN=ROOT/'protocol.json'
MEMORY=ROOT/'retention-bank.json.gz'
PREVIOUS=lead.ENTRY
CHALLENGER=lead.ROOT/'endpoint-empty.json.gz'
PAST=lead.ROOT/'results.json'
N={'practice':16,'held':12}
ROLES={'practice':('incumbent','staged'),'held':('incumbent','staged','protected')}
SEED=4511203
DEPTH=-.96
WIDTH=.105
MOTION=.022


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Changed physically acquired input')
        return p
    pool=C.mixed.h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,bounds,_=pool.reference.candidate_pool();paths=set(G.manifests(before=451))
    for k in ('tt437_terminal_learning','tt439_branchless_revision','tt443_continuation_value',
              'tt444_conditional_prior','tt445_optical_footprint','tt446_late_footprint','tt448_checkpoint_continuation',
              'tt449_advantage_field','tt450_live_control'):
        d=Path('artifacts')/k
        paths.update(d.glob('*plan.json'));paths.update(d.glob('**/protocol.json'))
    for f in paths:
        for r in G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    used={fp(i) for i in deny if i in raw};ids=[]
    for j in sorted(pool.eligible(raw,deny,bounds)):
        if j%16!=6 or fp(j) in used:continue
        used.add(fp(j));ids.append(j)
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (v:=int(rng.integers(1,2**30))) in seen:pass
        seen.add(v);return v
    ROOT.mkdir(parents=True,exist_ok=True);decks={}
    for j,(stage,n) in enumerate(N.items()):
        cards=[dict(pool.card(i,'full',z,rs()),opening='random',profile='reach',reply_seed=rs())
               for z,i in enumerate(ids[100*j:100*(j+1)])]
        cards.sort(key=lambda c:b.draw(c,0)[0])
        keep=[cards[int(k)] for a in np.array_split(np.arange(len(cards)),4) for k in rng.choice(a,n//4,replace=False)]
        rng.shuffle(keep);keep=[dict(c,index=i) for i,c in enumerate(keep)]
        decks[stage]=dict(assessment=keep,shots={str(c['id']):pool.rotate(raw[c['id']]).tolist() if isinstance(pool.rotate(raw[c['id']]),np.ndarray)
                                               else pool.rotate(raw[c['id']]) for c in keep},cap=G.CAP)
        _write(ROOT/f'{stage}-plan.json',decks[stage])
    refs=(Path(__file__),Path(lead.__file__),Path(old.__file__),Path(b.__file__),PREVIOUS,CHALLENGER,PAST,
          lead.PLAN,lead.ANCHOR,lead.path('practice','empty'),old.BANK,old.PLAN,b.BASE,C.core.ATLAS,G.FEEDS,G.COURSE.OPTIC,
          *(ROOT/f'{x}-plan.json' for x in N))
    p=dict(schema='tt451-empirical-motor-retention-with-late-transition',seed=SEED,
           pins={str(f):_hash(f) for f in refs},decks=decks,roles={k:list(v) for k,v in ROLES.items()},
           motor='The independent replicated TT444 cold readout remains active through the actual early movement. A real '
                 'suggested alternate comes from the independently acquired TT448 empty update. At current measured '
                 'inward depth -0.96 m, optionally keep its approach basis unchanged and smoothly substitute only the '
                 'two later bases. This late dimension is distinct from replacing the complete TT448 stroke. '
                 'All signed commands retain the original actuator caps and optical fallback.',
           acquisition='For each role play each of 16 fresh training points once to native ending. On the first physically '
                       'reached supported later proposal, staged tries the selected alternative once; incumbent plays as '
                       'before. Both keep all other strokes. Verify common actual far delivery, issued control prefix, '
                       'earlier and later causal observations and encoders. No rewind, active teacher or rehearsal of an '
                       'unissued action. The unselected entire incumbent stream and the matched changes train the readout.',
           retention='Keep independent actual ordinary positives and negatives tagged by the incumbent really issued. '
                     'Use acquired matched legal/powered deltas with the same default-to-proposal action pair. '
                     'Allow real local gains only, prefer nearby evidence of successful incumbent motion where matched '
                     'contrary evidence is weak. Never infer a reward for an unplayed alternative.',
           held='Fresh all-natural 12-start paired incumbent versus late stage alone versus stage plus retention. '
                'No held tuning or adaptation, including no admission off prior game identities. Track exact mastered '
                'misses, exact lost previous payments, typical complete games and whether acted-on later receives really change.')
    _write(PLAN,p);print('TT451 sealed',[(s,[c['id'] for c in v['assessment']]) for s,v in decks.items()],flush=True)
    return p


def learners():
    before=lead.incumbent(); new=lead.reload('held','empty');d=_read(CHALLENGER)
    if d['incumbent']!=_hash(PREVIOUS) or d['actual_practice']!=_hash(lead.path('practice','empty')) or new.steps!=d['actual_changed']:
        raise ValueError('Later challenger is not the actual earlier acquired experience')
    return before,new


def near_key(early,late):
    return np.r_[np.asarray(early)*.56,np.asarray(late)*.82]


def gap(A,k):
    return np.linalg.norm(np.asarray(A)-k,axis=-1)/np.sqrt(len(k))


def stage_gate(x):
    return x is not None and -.96>=x[1]>-1.49 and x[4]<-1.0


def earned(a):
    return .76*a['paid']+.24*a['powered']


class Protect:
    def __init__(self,bank):
        self.baseline=bank['baseline'];self.pair=bank['pairs'];self.radius=bank['radius']
    def judge(self,key,mode,new):
        normal=[r for r in self.baseline if r['mode']==mode]
        probes=[r for r in self.pair if r['mode']==mode and r['proposal']==new]
        ds=gap([z['state'] for z in normal],key) if normal else np.empty(0)
        dp=gap([z['state'] for z in probes],key) if probes else np.empty(0)
        pos=np.asarray([p['powered'] for p in normal],bool)
        dgood=float(min(ds[pos],default=10.));dfail=float(min(ds[~pos],default=10.))
        good=[(float(w),z) for w,z in zip(dp,probes,strict=True)
              if earned(z['alt'])>earned(z['ref']) and z['alt']['powered']]
        loss=[(float(w),z) for w,z in zip(dp,probes,strict=True) if earned(z['alt'])<earned(z['ref'])]
        win=min((d for d,z in good),default=10.);bad=min((d for d,z in loss),default=10.)
        visit={r['id'] for r in normal if r['powered'] and float(gap(r['state'],key))<.83*self.radius}
        protected=bool(visit and dgood<=dfail+.08*self.radius)
        n={z['id'] for d,z in good if d<self.radius}
        # Without an actual locally earned alternative, never replace one. In an
        # overlap with prior paid motion, require two distinct direct contrary results.
        certified=(win<self.radius and win+.08*self.radius<bad and (not protected or len(n)>=2))
        return bool(certified),dict(incumbent_paid_distance=dgood,incumbent_failed_distance=dfail,
                    nearest_actual_gain=win,nearest_actual_loss=bad,distinct_nearby_wins=len(n),
                    defended=protected,defended_sources=sorted(visit),approved=bool(certified))


def point(env,card,shot,found,alt,gate,stage,role):
    a,res=env;cam,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    W=np.asarray(_read(b.BASE)['weights']).reshape(b.old.course.SHAPE)
    arm=b.old.course.old.Feedback(W.copy());audit=b.old.course.old.Feedback(W.copy())
    ref=arm.home.copy();memory=b.Credit(None,False);target=None;active=None;first=None
    actions=[];start=process_time()
    for t in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        pending=memory.next_index()
        if not arm.latched and b.old.course.old.can_latch(x):
            if pending in memory.pending:active=pending
            elif pending>memory.last_attempt and b.old.course.old.family(x)>.40:
                early=b.local.key(x,q,ref,arm.prev_q)
                ok=np.all(np.where(b.MENU>0,(hi-ref)[:5],np.where(b.MENU<0,(ref-lo)[:5],.1))>.012,axis=1)
                j=found.choose(early,ok,None,False)[0]
                k=alt.choose(early,j,ok,None,False)[0]
                if memory.open(t,early,j,dict(incumbent=j,proposal=k,change=False,stage_state=None,phase=None)):
                    active=pending
            else:active=None
        if active not in memory.pending:active=None
        z=None if active is None else memory.pending[active]
        arm.w=W.copy();audit.w=W.copy()
        if z is not None:
            m=z['decision'];j=m['incumbent'];k=m['proposal']
            arm.w[:3]+=b.MENU[j];audit.w[:3]+=b.MENU[j]
            if m['phase'] is None and stage_gate(x):
                late=b.local.key(x,q,ref,arm.prev_q)
                key=near_key(z['key'],late)
                m.update(phase=t,stage_state=key.tolist(),stage_packet=dict(camera=x.tolist(),q=q.tolist(),ref=ref.tolist()))
                if k!=j and (stage=='held' or first is None):
                    if stage=='practice':
                        first=active
                        target=dict(t=t,slot=active,prefix=digest_json(actions),mode=j,proposal=k,phase=key.tolist(),
                                    actual_public=m['stage_packet'])
                    if role=='staged':m['change']=True
                    elif role=='protected':
                        yes,detail=gate.judge(key,j,k);m['change']=yes;m['retention']=detail
            if m['change'] and x is not None and x[4]<-.85:
                fraction=float(b.old.course.old.smooth((DEPTH-x[1])/WIDTH))
                arm.w[1:3]+=fraction*(b.MENU[k]-b.MENU[j])
        u,*_=arm.command(x,q,ref,stride,lo,hi);u0,*_=audit.command(x,q,ref,stride,lo,hi)
        memory.observe(t,x,np.max(np.abs(u-u0)),active);actions.append(u.tolist())
        obs=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        for e in obs[-1]['events']:
            if e['kind']=='legal_return':memory.event(t,int(e['side']))
        if obs[2] or obs[3]:break
    memory.end(t);events=a.events; pl=a.point_placements();arrives={x['leg']+1:x for x in pl['delivered']}
    for z in memory.finished:
        k=z['public_index'];x=arrives.get(k)
        if z['credited']!=bool(x) or x and (z['legal']!=bool(x['near_landed']) or z['powered']!=bool(x['near_landed'] and k+1 in arrives)):
            raise ValueError('Ordinary public credit did not align with actual physical score')
        z['native_input_audit']=C.mixed.h.arrival(events,x) if x else None
        z['native_contact_audit']=bool(x and x['near_contact'])
    status=next((e['kind'] for e in reversed(events) if e['kind'] in ('point','timeout','let')),None)
    scores=MP.audit(events,opening_side=1)
    if status is None or scores['opponent']!=len(arrives) or scores['learner']!=sum(p['near_landed'] for p in arrives.values()):
        raise ValueError('Not a natural full physical point')
    if any(q['target']!=list(b.draw(card,q['leg'])) for q in pl['requested']):
        raise ValueError('The native powered opponent law was not preserved')
    return dict(id=card['id'],terminal=status,score=scores,placements=pl,events=events,actions=actions,
                evidence=memory.finished,target=target,cpu_s=process_time()-start)


def path(stage,role):return ROOT/f'{stage}-{role}.json.gz'


def acquire_pair(q,r):
    x,y=q['target'],r['target']
    if bool(x)!=bool(y):raise ValueError('A late probe altered which causal opportunity it would begin from')
    if x is None:
        if q['actions']!=r['actions'] or digest_json(q['events'])!=digest_json(r['events']):
            raise ValueError('No staged correction nevertheless changed ordinary play')
        return None
    if x!=y:raise ValueError('The prospective prefix/camera/body at the late threshold is not physically matched')
    u,v=[next(a for a in row['evidence'] if a['public_index']==x['slot']) for row in (q,r)]
    if u['native_input_audit']!=v['native_input_audit'] or bool(u['credited'])!=bool(v['credited']):
        raise ValueError('Different actual receipt from an ostensibly matched proposal')
    if not u['credited']:return None
    values=lambda a:dict(paid=a['legal'],powered=a['powered'],touch=a['native_contact_audit'])
    return dict(id=q['id'],leg=x['slot']-1,mode=x['mode'],proposal=x['proposal'],state=x['phase'],ref=values(u),alt=values(v),
                actual_max_difference=v['peak_actual_change'],arrival=u['native_input_audit'],
                exact_measured_packet=True,physical_prefix=x['prefix'])


def fit():
    p=seal();a,b0=[_read(path('practice',role)) for role in ROLES['practice']]
    files=[path('practice',role) for role in ROLES['practice']];sha=[_hash(f) for f in files]
    if MEMORY.exists():
        d=_read(MEMORY)
        if d['protocol']!=_hash(PLAN) or d['physical_training']!=sha:raise ValueError('Actual learning data changed')
        return d
    expected=[c['id'] for c in p['decks']['practice']['assessment']]
    if any(doc['protocol']!=_hash(PLAN) or [r['id'] for r in doc['rows']]!=expected for doc in (a,b0)):
        raise ValueError('All prospective natural training points must finish before fitting')
    base=[];pairs=[];absent=[];no_motion=[]
    for w,v in zip(a['rows'],b0['rows'],strict=True):
        item=acquire_pair(w,v)
        if item is None:absent.append(w['id'])
        elif item['actual_max_difference']<=MOTION:no_motion.append(item)
        else:pairs.append(item)
        for z in w['evidence']:
            m=z['decision'];key=m['stage_state']
            if not z['credited'] or key is None:continue
            base.append(dict(id=w['id'],leg=z['public_index']-1,mode=m['incumbent'],state=key,paid=z['legal'],powered=z['powered']))
    nearest=[]
    for z in base:
        support=[v['state'] for v in base if v['id']!=z['id'] and v['mode']==z['mode']]
        if support:nearest.append(np.min(gap(support,z['state'])))
    rad=float(np.clip(np.quantile(nearest,.75)*1.40,.30,.72))
    g=[v for v in pairs if earned(v['alt'])>earned(v['ref']) and v['alt']['powered']]
    l=[v for v in pairs if earned(v['alt'])<earned(v['ref'])]
    d=dict(protocol=_hash(PLAN),physical_training=sha,baseline=base,pairs=pairs,radius=rad,absent=absent,
           non_material=no_motion,gain=[v['id'] for v in g],loss=[v['id'] for v in l])
    _write(MEMORY,d);print('TT451 trained protection',len(base),'actual changed pairs',len(pairs),'gains',d['gain'],'losses',d['loss'],
                           'support radius',rad,flush=True)
    return d


def run(stage,role):
    p=seal();f=path(stage,role);deck=p['decks'][stage]
    mode=Protect(fit()) if stage=='held' and role=='protected' else None
    fit_sha=_hash(MEMORY) if mode else None
    d=_read(f) if f.exists() else dict(protocol=_hash(PLAN),retention=fit_sha,rows=[])
    if d['protocol']!=_hash(PLAN) or d['retention']!=fit_sha or [r['id'] for r in d['rows']]!=[r['id'] for r in deck['assessment'][:len(d['rows'])]]:
        raise ValueError('Would silently change real training or held point')
    if len(d['rows'])==N[stage]:return d
    found,alt=learners()
    with b.world() as ar:
        for c in deck['assessment'][len(d['rows']):]:
            v=point(ar,c,deck['shots'][str(c['id'])],found,alt,mode,stage,role)
            d['rows'].append(v);_write(f,d)
            print('TT451',stage,role,len(d['rows']),c['id'],v['score']['learner'],v['score']['opponent'],
                 [(z['public_index'],z['decision']['incumbent'],z['decision']['proposal'],z['legal'],z['powered'])
                  for z in v['evidence'] if z['peak_actual_change']>MOTION],flush=True)
    return d


def complete():
    seal()
    for stage,roles in ROLES.items():
        if stage=='held':fit()
        for r in roles:run(stage,r)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','practice','fit','held','all'))
    a.add_argument('--role',default='incumbent')
    q=a.parse_args()
    if q.stage=='all':complete()
    elif q.stage in ('seal','fit'):globals()[q.stage]()
    elif q.role in ROLES[q.stage]:run(q.stage,q.role)
    else:raise ValueError('Role outside sealed causal comparison')
