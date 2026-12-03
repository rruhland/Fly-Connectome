"""Use retained motion outcomes to choose early practice corrections on new complete games."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import Value
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt438_ninth_ball_family as family
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt441_independent_receives')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'checkpoint.json'
ACQ=ROOT/'practice.json.gz'
T,C,MP,DT=family.T,family.C,family.MP,family.DT
SEED=4411203
N={'practice':12,'held':16}


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('The actual new release assignment or source model changed')
        return p
    earlier=_read(family.MODEL);result=_read(family.ROOT/'results.json')['held']
    if result['cold']['ninth_power']<=result['empty']['ninth_power']:
        raise ValueError('The archived conditional learner did not acquire a real powered change')
    old=C.mixed.h.old.base.low.pool;raw=old.measured_launches(T.G.FEEDS);_,_,seeds,banned,lim,_=old.reference.candidate_pool()
    for s in T.G.manifests(before=441):
        for z in T.G.fresh.records(_read(s)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):banned.add(i)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    # The old conditional docket has one raw launch, but all actual allocated reply RNGs are reserved.
    q=_read(family.PLAN);banned.add(q['origin']['id']);seeds.update(v[k] for s in ('practice','held') for v in q['dockets'][s] for k in ('request_seed','later_reply_seed'))
    shape=lambda i:digest_json({k:v for k,v in old.rotate(raw[i]).items() if k!='id'})
    past={shape(i) for i in banned if i in raw};options=[]
    for i in sorted(old.eligible(raw,banned,lim),key=lambda j:old.rotate(raw[j])['pos_x']):
        if i%16!=5 or shape(i) in past:continue
        options.append(i);past.add(shape(i))
    rng=np.random.default_rng(SEED);decks={k:[] for k in N}
    for a in np.array_split(options,4):
        z=list(map(int,rng.choice(a,7,replace=False)));decks['practice'].extend(z[:3]);decks['held'].extend(z[3:])
    def rs():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    allot={}
    for k,v in decks.items():
        rng.shuffle(v);a=[dict(old.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(v)]
        allot[k]=dict(assessment=a,shots={str(i):old.rotate(raw[i]) for i in v})
    p=dict(schema='tt441-prequential-acquisition-then-complete-new-points', decks=allot,menu=earlier['menu'],seed=SEED,
          pins={str(f):_hash(f) for f in (Path(__file__),Path(family.__file__),family.PLAN,family.MODEL,family.ROOT/'results.json',
                family.ACQ,family.prior.SEED_MAP,Path(T.old.__file__),T.PLAN,T.G.FEEDS,T.G.COURSE.OPTIC,C.core.ATLAS)},
          acquisition='All prospective original G5 scout points start from genuinely distinct measured releases with normal central RNG. '
              'Capture public first inbound latch and a preassigned later ordinal (second or third), when physically available. '
              'Expected benefit ranks the same four actuator coefficients with or without prior TT438/TT437 evidence. Use only '
              'outcomes already acquired before the target receive. Physically enact the union of the first two proposals from both rankings, '
              'from the achieved body and identical native incoming/score. Action zero is exactly measured, not simulated. '
              'Use identical seeded randomized tie rules offline. Missing arrivals, not attained later states, and failed arms stay in ledger.',
          deployment='One frozen prior-acquired direct feedback model incorporates new genuinely measured scores and retains only the '
              'ordinary TT438 actual practice as prior sensor-value rows. TT437 raw demonstration prior ranks practice candidates only. '
              'Same mounted arm/camera and native powered opponent, new sixteen unselected measured releases. Compare original G5 \'empty\' '
              'to direct feedback on every natural full point. Gates read only current public camera, encoders and issued ref. '
              'No planner, hidden case ID, scored future input, or action tape at deployment.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);print('TT441 sealed',decks,flush=True);return p


def draw_rank(menu,practice,prior,k,generator):
    u=np.arange(1,len(menu));tie=generator.permutation(u); tie_rank={i:j for j,i in enumerate(tie.tolist())}
    order={}
    for role,h in (('fresh',[]),('retained',prior)):
        score,_,_,_=family.values(menu,practice,k,h)
        order[role]=[int(i) for i in sorted(u,key=lambda j:(-score[j],tie_rank[j]))[:2]]
    return order


class Learner(family.Player):
    """The very same physical G5 law plus earned action differences, no motor planner."""
    def __init__(self,weights,menu,model,role):
        if model is not None: model=dict(new=model['new'],prior=())
        super().__init__(weights,menu,model,role)


def full(world,p,c,shot,role='empty',model=None,capture=False):
    a,r=world[:2];cam,rig,stride,lo,hi=r;menu=np.asarray(p['menu']);w=np.array(_read(family.prior.SEED_MAP)['weights']);
    actor=Learner(w,menu,model,role);a.launch(shot,card=c);a.partner.reset(seed=c['seed']);eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,T.G.COURSE.OPTIC)
    ref=actor.home.copy();controls=[];snaps=[];seen=0;target=c['index']%2+1;terminal='native_bound'
    for j in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,j,cam.capture() if j%2==0 else None,q)
        if capture and not actor.latched and T.old.can_latch(x):
            if seen in (0,target):
                ss=family.prior.local.batch.Snapshot(a,eye,rig,dict(tick=j,x=x.copy(),q=q.copy(),ref=ref.copy()))
                snaps.append(dict(fork=family.Fork(ss,actor),key=family.features(actor,x,q,ref).tolist(),tick=j,ordinal=seen));
            seen+=1
        u,_,_=actor.command(x,q,ref,stride,lo,hi);controls.append([j,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist()]);
        tr=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        if tr[2] or tr[3] or any(z['kind']=='point' for z in tr[-1]['events']):terminal=a.events[-1]['kind'];break
    events=a.events.copy();places=a.point_placements();score=MP.audit(events,opening_side=1);o={z['leg']:z for z in places['delivered']}
    if score['opponent']!=len(o) or score['learner']!=sum(x['near_landed'] for x in o.values()):raise ValueError('Lost native official score')
    c0=dict(id=c['id'],stop=terminal,events=events,placements=places,score=score,controls=controls,choices=actor.choice)
    return c0,snaps


def case_at(window,row):
    sec=window['tick']*DT;offers=row['placements']['delivered'];opts=[]
    for a,b in zip(offers,(*offers[1:],None),strict=True):
        start=a['far_contact']['time'];end=(a['near_contact']['time'] if a['near_contact'] else b['far_contact']['time'] if b else row['events'][-1]['time'])
        if start<=sec<end+1e-10:opts.append(a)
    if len(opts)!=1:return None
    a=opts[0];i=a['leg'];dt=C.mixed.h.arrival(row['events'],a)
    return i,dt,dict(paid=bool(a['near_landed']),power=bool(a['near_landed'] and any(z['leg']==i+1 for z in offers)))


def acquire(w,p):
    original=_read(family.MODEL);prior=original['new']+original['prior'];d=p['decks']['practice'];m=np.array(p['menu']);all_ids=[c['id'] for c in d['assessment']]
    seen=_read(ACQ) if ACQ.exists() else dict(protocol=_hash(PLAN),rows=[])
    if seen['protocol']!=_hash(PLAN) or [x['baseline']['id'] for x in seen['rows']]!=all_ids[:len(seen['rows'])]:raise ValueError('Practice physical source changed')
    learned=[u['lesson'] for a in seen['rows'] for u in a['receipts'] if u.get('lesson')]
    for c in d['assessment'][len(seen['rows']):]:
        r,probes=full(w,p,c,d['shots'][str(c['id'])],capture=True);tests=[]
        for b in probes:
            n=case_at(b,r);details={k:v for k,v in b.items() if k!='fork'}
            if n is None:tests.append(dict(**details,received=False,lesson=None));continue
            leg,exact,zero=n;k=np.asarray(b['key']);order=draw_rank(m,learned,prior,k,np.random.default_rng([SEED,c['seed'],leg]));out=[zero,*([None]*(len(m)-1))];branches={}
            # Each policy's first two appear physically in the matched data. Nothing in this candidate set used today's target outcome.
            for j in sorted(set(order['fresh']+order['retained'])):
                with patch.object(family,'LEG',leg):z,_=family.execute(w,b['fork'],'empty',probe=j,short=True)
                if z['ninth']!=exact:raise ValueError('Physically paired correction did not receive the exact new original ball')
                branches[str(j)]=z;out[j]=dict(paid=z['paid'],power=z['power'])
            lesson=dict(key=b['key'],grades=out);learned.append(lesson)
            tests.append(dict(**details,received=True,leg=leg,arrival=exact,order=order,lesson=lesson,alternatives=branches))
        seen['rows'].append(dict(baseline=r,receipts=tests));_write(ACQ,seen)
        print('TT441 actual practice',c['id'],r['score']['learner'],[(v.get('leg'),v.get('order')) for v in tests],flush=True)
    model=dict(protocol=_hash(PLAN),practice=_hash(ACQ),new=original['new']+learned,prior_disposition='TT437 archive outcomes were used for only proposal ranking, not deployment',menu=p['menu'])
    if MODEL.exists() and _read(MODEL)!=model:raise ValueError('Different actual continuations used for fit')
    if not MODEL.exists():_write(MODEL,model)
    return model


def hold(w,p,m):
    d=p['decks']['held']
    for role in ('empty','trained'):
        f=ROOT/f'held-{role}.json.gz';res=_read(f) if f.exists() else dict(protocol=_hash(PLAN),model=_hash(MODEL),rows=[])
        if res['protocol']!=_hash(PLAN) or res['model']!=_hash(MODEL) or [v['id'] for v in res['rows']]!=[c['id'] for c in d['assessment'][:len(res['rows'])]]:raise ValueError('Changed held pair or completed output')
        for c in d['assessment'][len(res['rows']):]:
            q,_=full(w,p,c,d['shots'][str(c['id'])],role,m);res['rows'].append(q);_write(f,res)
            print('TT441 real held',role,c['id'],q['score']['learner'],q['score']['opponent'],sum(bool(v['action']) for v in q['choices']),flush=True)


def tally(row):
    e=row['events'];p=row['placements'];o={v['leg']:v for v in p['delivered']};C0=Counter();rec={}
    for j,r in enumerate(p['requested']):
        leg=r['leg'];after=p['requested'][j+1]['time_s'] if j+1<len(p['requested']) else np.inf
        if leg not in o:
            feed=any(x['kind']=='legal_return' and x['side']==1 and r['time_s']<=x['time']<after for x in e)
            C0['eligible_far_failure' if feed else 'no_legal_feed']+=1;continue
        z=o[leg];power=bool(z['near_landed'] and leg+1 in o);m='paid' if z['near_landed'] else 'touch_fault' if z['near_contact'] else 'untouched'
        C0.update({m:1,'power':power,'delivered_opening':leg==0,'paid_opening':leg==0 and m=='paid'})
        rec[(leg,C.mixed.h.arrival(e,z))]=(m,power)
    return dict(C0),rec


def report():
    p=seal();z=_read(ACQ)['rows'];scores={};out={};acts={};t={k:_read(ROOT/f'held-{k}.json.gz')['rows'] for k in ('empty','trained')};cost={k:Counter() for k in ('fresh','retained')};trials=[]
    for r in z:
        for k in cost:cost[k]['assigned_games']+=1
        for v in r['receipts']:
            if not v.get('lesson'):
                for k in cost:cost[k]['missing_qualifying_actual_arrival']+=1
                continue
            y=v['lesson']['grades'];u={}
            for k,h in cost.items():
                h['scored_receipts']+=1;h['already_paid_powered']+=bool(y[0]['power']);
                first=next((i+1 for i,j in enumerate(v['order'][k]) if y[j]['power'] and not y[0]['power']),None)
                h['new_power_on_first']+=first==1;h['new_power_within_second']+=first is not None;u[k]=first
                h['first_candidate_protected_old_power']+=bool(y[0]['power'] and y[v['order'][k][0]]['power'])
            trials.append(dict(id=r['baseline']['id'],leg=v['leg'],exact=v['arrival'],first_actual_new=u,order=v['order']))
    pair=[];per={}
    for k,seq in t.items():
        if len(seq)!=N['held']:raise ValueError('Held games missing')
        c=Counter();per[k]=[];act=Counter();pays=[];far=[]
        for v in seq:
            g,rec=tally(v);c.update(g);per[k].append(rec);pays.append(v['score']['learner']);far.append(v['score']['opponent']);act.update(x['action'] for x in v['choices'])
        a=np.array(pays);scores[k]=pays;out[k]=dict(own=int(sum(a)),far=sum(far),median=float(np.median(a)),points=pays,
           max=int(max(a)),zeros=int(sum(a==0)),ge5=int(sum(a>=5)),ge10=int(sum(a>=10)),n=len(seq),native=dict(c),
           choices=dict(act),terminals=dict(Counter(v['stop'] for v in seq)))
    for a,b,x,y in zip(t['empty'],t['trained'],per['empty'],per['trained'],strict=True):
        exact=[dict(leg=i[0],hash=i[1],old=x[i],new=y[i]) for i in sorted(x.keys()&y.keys())]
        pair.append(dict(id=a['id'],same=a['id']==b['id'],scores=[a['score']['learner'],b['score']['learner']],exact=exact))
    d=np.asarray(scores['trained'])-np.asarray(scores['empty']);rng=np.random.default_rng(SEED+1)
    q=dict(protocol=_hash(PLAN),checkpoint=_hash(MODEL),train_order={k:dict(v) for k,v in cost.items()},actual_first_or_second=trials,
           held=out,paired=pair,mean_delta=float(d.mean()),paired_tally=[int(sum(d>0)),int(sum(d<0)),int(sum(d==0))],
           bootstrap95=np.quantile(rng.choice(d,size=(10000,len(d)),replace=True).mean(1),[.025,.975]).tolist())
    _write(ROOT/'results.json',q);print('TT441 result',out,'early candidate gains',q['train_order'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','all','report'));p.add_argument('--core',type=int,default=0);a=p.parse_args();q=seal()
    if a.stage=='all':
        T.world_init([a.core],Value('i',0));m=acquire(T.WORLD,q);hold(T.WORLD,q,m)
    if a.stage in ('all','report'):report()
