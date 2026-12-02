"""One actual RGB prefix, many referee-scored continuations from its attained returns."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt212_shared_prefix as shared, tt371_long_ordinary as long
from . import tt386_direct_rehearsal as pupil, tt388_direct_transfer as transfer
from . import tt391_residual_direct as raw, tt392_mixed_demonstrations as mixed
from . import tt394_wide_motor_corpus as public
from .tt19_view_full_game import digest_json
from .tt44_paired_credit import State
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt405_physical_batch')
PLAN = ROOT/'protocol.json'
FRESH = ROOT/'fresh'/'active-plan.json'
COURSE = ROOT/'course.json.gz'
PROOF = ROOT/'throughput.json'
MODEL = ROOT/'values.json'
LAW, G, MP = pupil.law, pupil.G, pupil.MP
SEED = 405021226
ALPHAS = (0.,.5,1.)
N = 8
CAP = 100  # Original 60 Hz clocks to official own return or natural loss; otherwise censored.
MAX_PER = 6
MIN_CUTS = 100
GATE = .26
BASE = .07
MIN_GAIN = .07
SCALE = np.array([.33,.55,.24,1.1,1.75,1.85])


def known():
    return {'ordinary':_read(long.LIVE),'mixed':_read(mixed.OUT)}


def public_at(role,r):
    if role=='mixed':
        g=r['tt392']; return np.asarray([q if q is not None else [np.nan]*6 for q in g['x']]),np.asarray(g['q']),np.asarray(g['ref'])
    with np.load(public.ROOT/f"{r['shot']['id']}.npz",allow_pickle=False) as g:
        return g['x'],g['q'],g['ref']


def plans(docs):
    source=[]
    for role,d in docs.items():
        for j,(c,r) in enumerate(zip(d['cards'],d['rows'],strict=True)):
            x,_,_=public_at(role,r); options=[]; missing=[]
            deliveries=r['placements']['delivered']
            for o in deliveries:
                a=o['far_contact']['time']; b=o['near_bounce']['time'];
                sep=next(e['time'] for e in r['events'] if e.get('collider')=='rival_racket' and a<=e['time']<=b)
                begin=int(np.ceil(sep/MP.DT-1e-7)); end=min(len(x)-2,int(np.ceil(b/MP.DT))+12)
                flags=np.flatnonzero(np.isfinite(x[begin:end]).all(1)&(x[begin:end,4]<-.9)&
                                     (-1.35<x[begin:end,1])&(x[begin:end,1]<GATE))
                if not len(flags):missing.append(o['leg']);continue
                options.append(dict(leg=o['leg'],tick=begin+int(flags[0]),start_public=x[begin+int(flags[0])].tolist(),
                                    actual_arrival=LAW.h.arrival(r['events'],o),far_strike_time_s=a,far_separation_time_s=sep,
                                    native_bounce=o['near_bounce']))
            n=min(MAX_PER,len(options))
            take=sorted({int((i+.5)*len(options)/n) for i in range(n)}) if n else []
            source.append(dict(role=role,index=j,id=c['id'],actual_offers=len(deliveries),missing_public_cut=missing,
                               cases=[options[i] for i in take]))
    return source


def reserve(banned):
    if FRESH.exists():return _read(FRESH)
    pool=LAW.h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool(); deny.update(banned)
    for f in G.manifests(before=405):
        for c in G.fresh.records(_read(f)):
            i=c.get('id',c.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    # Other concurrent explicit experimental families are removed before outcomes.
    candidates=sorted((i for i in pool.eligible(raw,deny,bounds) if i%16==13), key=lambda i:pool.rotate(raw[i])['pos_x'])
    rng=np.random.default_rng(SEED); selected=[int(i) for q in np.array_split(candidates,4) for i in rng.choice(q,size=2,replace=False)]
    rng.shuffle(selected)
    def seed():
        while (z:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(z);return z
    c=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(selected)]
    d=dict(assessment=c,shots={str(i):pool.rotate(raw[i]) for i in selected},cap=G.CAP,eligible=len(candidates))
    FRESH.parent.mkdir(exist_ok=True,parents=True);_write(FRESH,d);return d


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Changed physical course or controller after sealing')
        return p
    pupil.checked(); docs=known(); roster=plans(docs)
    rest={z['id'] for z in roster}; f=reserve(rest)
    count=sum(len(z['cases']) for z in roster)
    with np.load(pupil.POLICY) as b: excluded=rest | set(b['groups'].tolist())
    if count<MIN_CUTS or excluded & {x['id'] for x in f['assessment']}:raise ValueError(f'Physical releases insufficient or overlap ({count})')
    proof_source=next(r for r in roster if r['role']=='ordinary' and r['id']==7428)
    pinfiles=(Path(__file__),Path(shared.__file__),long.LIVE,mixed.OUT,public.ROOT/'corpus.json',pupil.POLICY,pupil.PLAN,
              Path(pupil.__file__),Path(raw.__file__),LAW.PLAN,G.COURSE.OPTIC,G.FEEDS,MP.BANK,FRESH,
              *(public.ROOT/f"{r['id']}.npz" for r in roster if r['role']=='ordinary'))
    p=dict(schema='tt405-actual-rgb-bank-amortized-real-referee-training',pins={str(f):_hash(f) for f in pinfiles},
           roster=roster,eligible_cuts=count,held=[c['id'] for c in f['assessment']],
           throughput=dict(release=proof_source['id'],cases=[proof_source['cases'][i] for i in (0,2,5)],
                           requirement='Require the same actual command, full public and native receipt for each of nine pairs. '
                                       'Report process CPU savings including one shared full RGB prefix and every suffix versus independently '
                                       'replaying the corresponding physical prefix headlessly before each same RGB suffix. Use exact repetition '
                                       'even if savings are modest; 25% is an engineering target, not an assignment filter.'),
           training='Keep both historical full physical training archives. Use only attained legal far receipts, from first '
                    'public nearward optical cue below +.26 m, after actual physical far separation. Take at most six evenly '
                    'spaced eligible cuts per whole release (not by payment or lead quality). Prefix state authorizes only harness '
                    'initialization; action sees ordinary current optical/own encoder/command history. For each cut, short real '
                    'continuations with blend .0/.5/1 of raw field and original TT386 one-step direct action, same plant and '
                    'powered peer. Stops only on own legal landing, natural terminal or 100-control cap. Missing far actual offers, '
                    'ledgers without a timed cue, timeouts and caps give no false payoff.',
           learning='Fit one local context-conditioned blend to comparative real binary payments, using only releases with all '
                    'three resolved branches on the same actual arrival. Log exact strict matches separately. Grant a near-bounce '
                    'numerical tolerance only after the same immutable pre-cut far strike/separation: <=1e-8 s and m, '
                    '<=1e-7 m/s and <=1e-6 rad/s, below physical resolution. The blank comparator always chooses raw (zero). No teacher '
                    'input, simulator search, reward shaping, command queue or day-of-held learning. At each live receive the same '
                    'causal optical gate chooses one blend, then executes the corresponding single feedback command each tick. '
                    'Retain raw unless a local difference is at least .07 and neighborhood support is at least four effective rows.',
           evaluation='All eight independently recorded fresh mixed full games, blank and learned, same actual environment and '
                      'seeds, report full score and exact matched receipt changes. Advancement needs positive total without the '
                      'largest pair, nondecreasing median and no loss of a previously powered-paid exact reception.')
    _write(PLAN,p);print('TT405 sealed',count,'distinct cuts',p['held'],flush=True);return p


def key(x,q,ref):
    return np.r_[np.asarray(x)/SCALE,.5*(np.asarray(ref[:5])-q[:5])/.23]


class Local:
    def __init__(self,data=None):
        self.x=None if data is None else np.asarray(data['features']); self.y=None if data is None else np.asarray(data['payoff'])

    def alpha(self,k):
        if self.x is None:return 0.
        distance=np.linalg.norm(self.x-k,axis=1); order=np.argsort(distance,kind='stable')[:20]
        d=distance[order];w=np.exp(-.5*(d/.90)**2)
        support=float(w.sum())
        if support<4:return 0.
        means=(w@self.y[order])/(support+2.)
        contrasts=means-means[0]
        i=int(np.argmax(contrasts))
        return ALPHAS[i] if contrasts[i]>=MIN_GAIN+BASE/max(support,1.) else 0.


class Reader:
    """Single clipped one-step joint rate sheaf, latched by public score boundaries."""
    def __init__(self,base,home,field=None,*,constant=None):
        self.base,self.home,self.field,self.constant=base,np.asarray(home),field,constant
        self.pupil=pupil.Direct();self.policy_hash=_hash(MODEL) if field is not None and MODEL.exists() else 'zero-blend'
        self.begin()

    def begin(self):
        self.pupil.begin();self.raw=raw.Ordinary(self.base,self.home);self.calls=Counter();self.dist=self.pupil.dist
        self.active=False;self.alpha=0.;self.far=False;self.picks=[]

    def history(self, *, sensed, previous_q, older_q, last_action, near, lost):
        self.raw.inbound=sensed; self.pupil.prev,self.pupil.older=(np.asarray(k).copy() for k in (previous_q,older_q))
        self.pupil.last=last_action.copy();self.pupil.near=near;self.pupil.lost=lost;self.alpha=self.constant;self.active=True

    def command(self,x,q,ref,stride,lo,hi):
        if not self.active and x is not None and x[4]<-.9 and -1.35<x[1]<GATE:
            self.active=True;self.alpha=self.constant if self.constant is not None else self.field.alpha(key(x,q,ref)) if self.field is not None else 0.
            self.picks.append(float(self.alpha))
        z=raw.wire(self.raw.get(x,q),ref,stride,lo,hi)
        if self.alpha:
            u,k,s=self.pupil.command(x,q,ref,stride,lo,hi)
            z=(1-self.alpha)*z+self.alpha*u
            z=np.clip((np.clip(ref+z*stride,lo,hi)-ref)/stride,-.8,.8)
        else:
            # Carry the actual public history without evaluating an unissued pupil.
            if self.pupil.prev is None:self.pupil.prev=q.copy()
            self.pupil.older,self.pupil.prev=self.pupil.prev,q.copy()
            if x is None:
                self.pupil.lost+=1
                if self.pupil.lost>9:self.pupil.near=False
            else:
                self.pupil.lost=0
                if x[4]<-.9 and x[1]<-.65:self.pupil.near=True
                if x[4]>.9 and x[1]>.42:self.pupil.near=False
        self.pupil.last=z.copy();self.calls[str(self.alpha)]+=1
        return z,x,0

    def public_reward(self,sides):
        for side in sides:
            if side==-1:self.far=True
            elif side==1 and self.far:self.active=False;self.far=False


class Snapshot:
    def __init__(self,a,eye,rig,packet):
        self.plant=State(a);self.color=a.model.geom_rgba.copy();self.eye=deepcopy(eye,{id(rig):rig});self.packet=packet

    def restore(self,a,rig):
        self.plant.restore(a);a.model.geom_rgba[:]=self.color
        return deepcopy(self.eye,{id(rig):rig}),self.packet


def prepare(a,res,card,row,item,case_list):
    cam,rig,stride,lo,hi=res;expect,q0,r0=public_at(item['role'],row)
    a.launch(row['shot'],card=card);a.partner.reset(seed=card['seed']);eye=MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    ref=np.asarray(r0[0]).copy();last=np.zeros(6);prev=older=a.joints.copy();seen=near=False;lost=0
    clicks={v['tick']:v for v in case_list};out={}
    for t in range(max(clicks)+1):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        if t in clicks:
            case=clicks[t]
            if x is None or not np.allclose(x,expect[t],rtol=0,atol=1e-9) or not np.array_equal(q,q0[t]) or not np.allclose(ref,r0[t],rtol=0,atol=1e-9):
                raise ValueError(f'Actual restored training source camera/encoder/reference mismatch: {item["id"]} clock {t}')
            out[t]=Snapshot(a,eye,rig,dict(t=t,x=np.asarray(x).copy(),q=q.copy(),ref=ref.copy(),sensed=seen,near=near,lost=lost,
                                          previous_q=prev,older_q=older,last_action=last,case=case))
        if t==max(clicks):break
        if x is None:
            lost+=1
            if lost>9:near=False
        else:
            lost=0
            if x[4]<-.9 and x[1]<-.90:seen=True
            if x[4]<-.9 and x[1]<-.65:near=True
            if x[4]>.9 and x[1]>.42:near=False
        u=np.asarray(row['actions'][t]);ret=a.exchange(u,MP.FAR_COMMAND)
        if ret[2] or ret[3]:raise ValueError('Actual source ended before its last requested physical checkpoint')
        ref=np.clip(ref+u*stride,lo,hi);older,prev=prev,q.copy();last=u
    if digest_json(a.events)!=digest_json([e for e in row['events'] if e['time']<=a.data.time+1e-9]):
        raise ValueError('Source physical recorded prefix changed')
    return out


def headless(a,card,row,t):
    a.launch(row['shot'],card=card);a.partner.reset(seed=card['seed'])
    for k,u in enumerate(row['actions'][:t]):
        if k%2==0:shared.prepare_rgb_state(a)
        v=a.exchange(u,MP.FAR_COMMAND)
        if v[2] or v[3]:raise ValueError('Strong conventional prefix replay ended early')
    if t%2==0:shared.prepare_rgb_state(a)


def suffix(a,res,eye,s,reader):
    cam,_,stride,lo,hi=res; t0=s['t']; ref=s['ref'].copy();case=s['case'];reader.begin()
    reader.history(**{k:s[k] for k in ('sensed','previous_q','older_q','last_action','near','lost')})
    scored=None; native_start=len(a.events); ulog=[];slog=[]; actual_far_before=sum(e['kind']=='legal_return' and e.get('side')==-1 for e in a.events)
    expected_leg=case['leg']; received=actual_far_before>expected_leg
    for t in range(t0,t0+CAP):
        q,x=(s['q'],s['x']) if t==t0 else (a.joints.copy(),None)
        if t!=t0:x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=reader.command(x,q,ref,stride,lo,hi);ref=np.clip(ref+u*stride,lo,hi)
        ulog.append(u.tolist());slog.append([None if x is None else x.tolist(),q.tolist()]);trans=a.exchange(u,MP.FAR_COMMAND)
        for e in trans[-1]['events']:
            if e['kind']=='legal_return' and e.get('side')==-1:received=True
            if e['kind']=='legal_return' and e.get('side')==1 and received:scored=1
        if scored==1:break
        if trans[2] or trans[3]:
            if received and any(e['kind']=='point' for e in trans[-1]['events']):scored=0
            break
    actual=next((o for o in a.point_placements()['delivered'] if o['leg']==expected_leg),None)
    if scored is not None and not actual:raise ValueError('A branch label lacked a real served receipt')
    arrival=LAW.h.arrival(a.events,actual) if actual else None
    equal=False
    if actual:
        q,r=actual['near_bounce'],case['native_bounce']
        equal=(abs(q['time']-r['time'])<=1e-8 and abs(actual['far_contact']['time']-case['far_strike_time_s'])<=1e-8 and
               all(np.allclose(q[k],r[k],rtol=0.,atol=s) for k,s in [('ball',1e-8),('velocity',1e-7),('spin',1e-6)]))
    terminal=a.events[native_start:]
    return dict(reward=scored,arrival=arrival,ticks=len(ulog),actions_sha256=digest_json(ulog),
                public_sha256=digest_json(slog),events_sha256=digest_json(terminal),
                native_tail=terminal,full_actual_score=MP.audit(a.events,opening_side=1),
                actual_touch=bool(actual and actual['near_contact']),same_bounce_within_native_resolution=equal)


@contextmanager
def resources(role,ready):
    with (LAW.coach(LAW.draw,Counter()) if role=='mixed' else nullcontext(),LAW.h.old.base.native.driver.enabled(),
          MP.centered(ready),closing(LAW.OP.arena()) as a):
        res=MP.resources(a)
        with closing(res[0]):
            with np.load(MP.BANK) as d: field=MP.DeepField(d,'local')
            yield a,res,field


def timer():return (process_time(),perf_counter())


def elapsed(t):return [x-y for x,y in zip(timer(),t,strict=True)]


def proof():
    p=seal(); d=known()['ordinary']; item=next(x for x in p['roster'] if x['id']==p['throughput']['release'])
    c,r=d['cards'][item['index']],d['rows'][item['index']];cases=p['throughput']['cases']; rows=[]
    with resources('ordinary',d['ready']) as (a,res,field):
        # Prime detector and native flight kernels on a real prefix before timing any arm.
        prepare(a,res,c,r,item,cases[:1]); t=timer();bank=prepare(a,res,c,r,item,cases); prep=elapsed(t)
        for case in cases:
            for alpha in ALPHAS:
                b=bank[case['tick']]; reader=Reader(field,d['ready'],constant=alpha);t=timer();eye,s=b.restore(a,res[1]);
                one=suffix(a,res,eye,s,reader);snap=elapsed(t)
                t=timer();headless(a,c,r,case['tick']); eye=deepcopy(b.eye,{id(res[1]):res[1]});
                two=suffix(a,res,eye,s,reader);cold=elapsed(t)
                if one!=two:raise ValueError(f'Fast physical snapshot changed exact suffix on receipt {case["leg"]}/{alpha}')
                rows.append(dict(case=case['leg'],alpha=alpha,tick=case['tick'],snapshot_s=snap,independent_prefix_s=cold,
                                 outcome={k:v for k,v in one.items() if k!='native_tail'}))
                print('TT405 exact proof branch',case['leg'],alpha,'cached/direct CPU',round(snap[0],3),round(cold[0],3),flush=True)
    fast=np.asarray(prep)+np.sum([r['snapshot_s'] for r in rows],axis=0);old=np.sum([r['independent_prefix_s'] for r in rows],axis=0)
    out=dict(protocol=_hash(PLAN),cpu_wall_s=dict(shared_prepare=prep,bank_and_all_real_suffixes=fast.tolist(),
                                                independent_headless_acquisition=old.tolist()),
             gain=(1-fast/old).tolist(),meets_cpu_target=bool(fast[0]<.75*old[0]),exact_branches=rows)
    _write(PROOF,out);print('TT405 parity/time',fast,old,out['gain'],flush=True);return out


def train():
    p=seal(); check=_read(PROOF)
    if check['protocol']!=_hash(PLAN) or len(check['exact_branches'])!=9:raise ValueError('No established prefix/suffix state parity')
    doc=known(); history=_read(COURSE) if COURSE.exists() else dict(protocol=_hash(PLAN),games=[])
    if history['protocol']!=_hash(PLAN):raise ValueError('Different bank assignment on resume')
    for role in ('ordinary','mixed'):
        d=doc[role]
        with resources(role,d['ready']) as (a,res,field):
            readers={v:Reader(field,d['ready'],constant=v) for v in ALPHAS}
            for item in (x for x in p['roster'] if x['role']==role):
                if item['id'] in {z['id'] for z in history['games']}:continue
                c,r=d['cards'][item['index']],d['rows'][item['index']];tg=timer(); outputs=[]
                if item['cases']:
                    bank=prepare(a,res,c,r,item,item['cases']);prep=elapsed(tg)
                    for case in item['cases']:
                        b=bank[case['tick']]; branch=[]
                        for alpha in ALPHAS:
                            eye,s=b.restore(a,res[1]);branch.append(suffix(a,res,eye,s,readers[alpha]))
                        outputs.append(dict(case=case,features=key(s['x'],s['q'],s['ref']).tolist(),branches=branch))
                else:prep=[0.,0.]
                history['games'].append(dict(id=item['id'],role=role,active=outputs,total_s=elapsed(tg),prep_s=prep))
                _write(COURSE,history)
                print('TT405 real course',item['id'],len(outputs),'results',[sum(q['branches'][i]['reward']==1 for q in outputs) for i in range(3)],flush=True)
    return history


def fit():
    p=seal(); hist=_read(COURSE)
    if hist['protocol']!=_hash(PLAN) or {v['id'] for v in hist['games']}!={z['id'] for z in p['roster']}:
        raise ValueError('Fixed chronological physical continuation course is incomplete')
    examples=[];statuses=Counter()
    for game in hist['games']:
        for r in game['active']:
            b=r['branches'];status=[z['reward'] for z in b]; arrivals=[z['arrival'] for z in b]
            if None in status:statuses['unresolved']+=1;continue
            if not all(q['same_bounce_within_native_resolution'] for q in b):statuses['different_native_incoming']+=1;continue
            statuses['exact_physical_comparison' if all(z==r['case']['actual_arrival'] for z in arrivals) else 'numerically_matched_physical_comparison']+=1
            if len(set(status))>1:statuses['real_choice_effect']+=1
            examples.append((r['features'],status,game['id'],r['case']['leg']))
    if not examples:raise ValueError(f'No physically matched rewards available for fitting: {statuses}')
    x,y,i,j=map(list,zip(*examples,strict=True));out=dict(protocol=_hash(PLAN),course=_hash(COURSE),features=x,payoff=y,
                                                        release=i,leg=j,statuses=statuses)
    if MODEL.exists() and _read(MODEL)!=out:raise ValueError('Refusing to replace the frozen model')
    if not MODEL.exists():_write(MODEL,out)
    print('TT405 fit',len(y),statuses,np.sum(y,axis=0),flush=True);return out


def held(role):
    p=seal(); d=_read(FRESH); model=fit();res=ROOT/f'{role}.json.gz'
    read=Local(model) if role=='learned' else None
    with np.load(MP.BANK) as f:base=MP.DeepField(f,'local')
    reader=Reader(base,_read(LAW.SOURCE)['ready'],read);loop=pupil.play(reader)
    def instrument(*a,**k):
        ar=a[0];origin=ar.exchange
        def step(u,v):
            got=origin(u,v);reader.public_reward(e['side'] for e in got[-1]['events'] if e['kind']=='legal_return');return got
        with patch.object(ar,'exchange',step):r=loop(*a,**k)
        r['tt405']=dict(protocol=_hash(PLAN),policy=role,picks=reader.picks[:]);return r
    with (patch.object(LAW,'seal',lambda:{'full_active':d}),patch.object(LAW,'ROOT',FRESH.parent),
          patch.object(MP,'DeepField',lambda *a,**kw:None),patch.object(G,'ContinuePlayer',pupil.Checkpoint),patch.object(MP,'play',instrument)):
        pupil.benchmark.play(LAW.SOURCE,res,'mixed')
    return LAW.h.finished(res,len(p['held']))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','proof','train','fit','blank','learned'));k=a.parse_args().stage
    {'seal':seal,'proof':proof,'train':train,'fit':fit}.get(k,lambda:held(k))()
