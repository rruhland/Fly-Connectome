"""Acquire a measured low face entry progressively, then use the original opponent."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt273_cell_opponent as opponent, tt278_fresh_cell_transfer as prior
from . import tt280_short_low_audit as low, tt287_ordinary_cell_learning as ordinary
from . import tt288_face_entry_audit as proxy
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK, measured_launches
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT=Path('artifacts/tt292_face_curriculum')
PLAN=ROOT/'protocol.json'
RESULTS=ROOT/'results.json'
SOURCE=prior.BANKS['after']
GAME,FEEDS=prior.GAME,prior.train.FEEDS
ORDINARY=opponent.portfolio
HELD=(4944,11500)
STAGES=('slow-high','bridge','ordinary-pace')
PER_STAGE=5
CAP=4
SEED=292021226
DT=1./60.

# Same left low-family lateral range in every phase. The teaching degrees
# of freedom are bounce height, available time, and late approach pace.
WINDOWS={
    'slow-high':((- .215,- .145),(-1.285,-1.205),(1.090,1.132),(2.52,2.90)),
    'bridge':((- .215,- .145),(-1.275,-1.195),(1.054,1.088),(2.88,3.20)),
    'ordinary-pace':((- .215,- .145),(-1.265,-1.185),(1.012,1.054),(3.23,3.66)),
}


def menu(c,leg,stage):
    if leg:
        return ORDINARY(c,leg)
    r=np.random.default_rng([c['seed'],SEED,0])
    lo,hi=np.asarray(WINDOWS[stage]).T
    nominal=r.uniform(lo,hi)
    # A small ordered portfolio inside the same announced phase, not
    # fallback to an easier sector when the assigned real shot fails.
    targets=[nominal]
    for blend in (.52,.83):
        x=lo+(.45+.20*r.random(4))*(hi-lo)
        targets.append(blend*x+(1.-blend)*nominal)
    return [dict(rank=j,sector='core',stratum='face:'+stage,target=v.tolist())
            for j,v in enumerate(targets)]


def fingerprint(shot):
    return digest_json([v for k,v in sorted(shot.items()) if k!='id'])


def assignments():
    old=_read(prior.PLAN)
    denied=set(old['excluded_recorded_release_ids'])|set(old['candidate_ids_sorted'])|set(HELD)
    seeds=set()
    for p in ordinary.manifests(before=292):
        for r in prior.records(_read(p)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):
                denied.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    shots=measured_launches(FEEDS)
    denied_fp={fingerprint(shots[i]) for i in denied if i in shots}
    lo,hi=np.asarray(old['measurement_limits'])
    pool=[]
    for i,row in sorted(shots.items()):
        f=fingerprint(row)
        if i in denied or f in denied_fp or not np.all((np.asarray([row[k] for k in prior.KEYS])>lo)
                                                       & (np.asarray([row[k] for k in prior.KEYS])<hi)):
            continue
        denied_fp.add(f); pool.append(i)
    if len(pool)<PER_STAGE*len(STAGES):
        raise ValueError('Insufficient preregistered fresh physical launches')
    r=np.random.default_rng(SEED)
    vector=r.choice(pool,PER_STAGE*len(STAGES),replace=False)
    def seed():
        while (v:=int(r.integers(1,2**30))) in seeds:
            continue
        seeds.add(v)
        return v
    cards=[dict(card(int(i),'full',j,seed()),reply_seed=seed(),profile='reach',opening='random')
           for j,i in enumerate(vector)]
    return {p:cards[i*PER_STAGE:(i+1)*PER_STAGE] for i,p in enumerate(STAGES)},len(pool)


def seal():
    if PLAN.exists():
        return checked()
    stages,n=assignments()
    d=_read(prior.ROOT/'after.json.gz')
    held=[next(c for c in d['cards'] if c['id']==j) for j in HELD]
    pins=(Path(__file__),SOURCE,ordinary.weights(SOURCE),FEEDS,prior.PLAN,prior.ROOT/'after.json.gz',
          Path(opponent.__file__),opponent.ATLAS,opponent.ROUTES,GAME.prior.course.OPTIC)
    p=dict(schema='tt292-distinct-progressive-physical-face-course',stages=stages,held=held,
           inputs={str(q):_hash(q) for q in pins},windows={k:np.asarray(v).tolist() for k,v in WINDOWS.items()},
           original_bank=_read(SOURCE)['rows'][-1]['memory']['after'],remaining_distinct_launches=n,
           schedule='Each assigned stage starts five real short points, all counted even when the far arm '
                    'fails. The far player retains exact stock hardware, native bounce, powered actuation and '
                    'interception support. Only the first physical response portfolio is staged. Later replies '
                    'use the full unchanged TT273 law. Start high and slower at the same lateral family; lower '
                    'it and restore pace in two increments. Advance only after at least two distinct releases '
                    'actually pay and are answered and have an independently camera-qualified face opportunity. '
                    'No substitute starts, synthetic feeds, privileged state or target identity in the learner.',
           acquisition='The actual ordinary reward learner keeps only the first scored receive if it has a '
                       'coherent stereo glimpse of an inboard face crossing and a visible forward departure. '
                       'The exact trajectory fragments remain ordinary; the observer is attached at reward time, '
                       'never to the actuator. The first easy stage also runs the exact entrance bank frozen '
                       'against every same physical lesson. If all three stages qualify, compare the same frozen '
                       'entrance and attained bank in complete unchanged TT273 points on two independently '
                       'preassigned archived real low arrivals; these are held from teaching, not first-time tests.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p)
    print('TT292 assigned', {k:[r['id'] for r in v] for k,v in stages.items()},[c['id'] for c in held],flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Past receipt, phase or hardware changed')
    return p


def public_entry(frames):
    """Infer a realized face opportunity from public RGB and own pose, after the action."""
    arrival=[i for i,w in enumerate(frames) if w['x'] is not None and w['x'][4]<-1.25 and
             -1.65<w['x'][1]<-1.065 and w['tick']%2==0]
    if not arrival:
        return dict(status='not_seen')
    first=arrival[0]
    # First positively observed same-leg reversal only; later receptions or
    # the far player's stroke cannot retrospectively mark the time of our hit.
    onward=next((i for i,w in enumerate(frames[first+1:],start=first+1)
                 if w['x'] is not None and w['x'][4]>1.10 and
                 -1.62<w['x'][1]<.20 and w['tick']-frames[first]['tick']<=47),None)
    if onward is None:
        return dict(status='censored_outgoing')
    prev=[i for i in arrival if i<onward]
    front=None
    for k in reversed(prev):
        if k-2 not in prev:
            continue
        t0=frames[k]['tick']; x=np.asarray(frames[k]['x'])
        # Two consecutive independent observations predict a common crossing.
        old=np.asarray(frames[k-2]['x'])
        hits=[]
        for w in frames[k:onward+1]:
            eta=(w['tick']-t0)*DT
            if eta>.117:
                break
            q=low.forecast(x,eta)
            a=proxy.face_proxy(q,w['blade'],w['normal'])
            hits.append((w,a,q,eta))
        for a,b in zip(hits,hits[1:]):
            if a[1]['front_gap_m']<0. or b[1]['front_gap_m']>=0.:
                continue
            w,contact,xyz,eta=min((a,b),key=lambda v:abs(v[1]['front_gap_m']))
            spread=float(np.linalg.norm(low.forecast(old,eta+2*DT)-xyz))
            if spread>.024 or abs(contact['front_gap_m'])>.039:
                continue
            front=dict(estimated_tick=w['tick'],pair_available_tick=t0,agreement_m=spread,
                       radial_m=contact['radial_m'],quality_frame_tick=frames[onward]['tick'],
                       outgoing_visible=frames[onward]['x'][3:6],forecast_xyz=xyz.tolist())
            break
        if front:
            break
    if front is None:
        return dict(status='ambiguous_face')
    return dict(status='face' if front['radial_m']+.50*front['agreement_m']<=.078 else 'rim_or_ambiguous',**front)


class FaceRecorder(ContinuePlayer):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.ik=BladeIK(self.engine.twin)

    def begin(self):
        super().begin()
        self.timeline=[]

    def step(self,t,eye,x,q,ref,base):
        stock=super().step(t,eye,x,q,ref,base)
        blade,normal=self.ik.pose(q[:5])
        self.timeline.append(dict(tick=t,x=None if x is None else x.tolist(),blade=blade.tolist(),
                                  normal=normal.tolist()))
        return stock


def stage_pass(d):
    return sum(r['tt292']['qualification'] for r in d['rows'])>=2


def enact(name,source,cards,stage,*,training=False,held=False):
    p=checked()
    out=ROOT/(name+'.json.gz')
    plan=ROOT/(name+'-plan.json')
    deck='practice' if training else 'assessment'
    sheet={deck:cards,'parent_sha256':_hash(PLAN),'stage':stage,'source_sha256':_hash(source)}
    if plan.exists() and _read(plan)!=sheet:
        raise ValueError('Assigned learning history changed')
    if not plan.exists():
        _write(plan,sheet)
    if out.exists() and len(_read(out)['rows'])==len(cards):
        return _read(out)
    before=GAME.prior.mpc.play
    def log(*a,**k):
        model=a[10]
        earned=[]
        literal=model.priors.keep
        def keep(archive,leg):
            if earned:
                return 0
            sight=public_entry(model.timeline)
            n=literal(archive,leg) if sight['status']=='face' else 0
            earned.append(dict(visual=sight,snippets=n))
            return n
        with patch.object(model.priors,'keep',keep):
            r=before(*a,**k)
        offers=r['placements']['delivered']; req=r['placements']['requested']
        if stage and any(q['portfolio']!=menu(a[7],j,stage) for j,q in enumerate(req)):
            raise ValueError('Far stage attempted a different target law')
        one=offers[0] if offers else None
        qualified=bool(one and one['near_landed'] and len(offers)>1)
        visible=earned[0]['visual'] if earned else public_entry(model.timeline)
        if not training and r['memory']['before']!=r['memory']['after']:
            raise ValueError('Frozen bank unexpectedly changed')
        r['tt292']=dict(stage=stage,face_visual=visible,credited_snippets=earned[0]['snippets'] if earned else 0,
                        opening_paid=bool(one and one['near_landed']),answered=qualified,
                        qualification=bool(qualified and visible['status']=='face'),
                        requests=len(req),offers=len(offers),uncommitted=sum(q['selected_index'] is None for q in req),
                        offered_open=one is not None, receive_line=None if one is None else one['receive_line'])
        print(name,a[7]['id'],r['score']['learner'],r['score']['opponent'],r['tt292'],flush=True)
        return r
    def portfolio(c,leg,fallback=True):
        return menu(c,leg,stage) if stage else ORDINARY(c,leg,fallback)
    args=argparse.Namespace(n=len(cards),mode='live' if training else 'frozen',deck=deck,cap=240 if held else CAP,
                            feeds=FEEDS,resume=out.exists())
    with (patch.object(GAME,'full',opponent),patch.object(opponent,'portfolio',portfolio),
          patch.object(GAME.prior.mpc,'play',log)):
        GAME.evaluate(args,source,plan,out,'full',FaceRecorder)
    result=_read(out)
    if len(result['rows']) != len(cards):
        raise ValueError('Incomplete physical phase')
    return result


def metrics(d):
    rows=d['rows']; y=[r['tt292'] for r in rows]
    scored=[r['score']['learner'] for r in rows]
    real=[w['receive_line'] for w in y if w['receive_line']]
    return dict(starts=len(y),offered=sum(w['offered_open'] for w in y),requests=sum(w['requests'] for w in y),
                uncommitted=sum(w['uncommitted'] for w in y),own=scored,opening_paid=sum(w['opening_paid'] for w in y),
                answered=sum(w['answered'] for w in y),qualified=sum(w['qualification'] for w in y),
                snippets=sum(w['credited_snippets'] for w in y),
                receive_speed_median_mps=float(np.median([-v['velocity'][1] for v in real])) if real else None,
                receive_height_median_m=float(np.median([v['xyz'][2] for v in real])) if real else None,
                memory=d['rows'][-1]['memory']['after'])


def paired(a,b):
    results=[]
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        oa=x['placements']['delivered'][:1]; ob=y['placements']['delivered'][:1]
        same=bool(oa and ob and proxy.native_key(oa[0])==proxy.native_key(ob[0]))
        results.append(dict(id=c['id'],same_opening=same,opening_payment=[bool(o and o[0]['near_landed']) for o in (oa,ob)],
                            opening_touch=[bool(o and o[0]['near_contact']) for o in (oa,ob)],
                            native_far=[x['score']['opponent'],y['score']['opponent']],
                            native_own=[x['score']['learner'],y['score']['learner']]))
    return results


def run():
    p=seal()
    current=SOURCE
    result=dict(stage=[],held=None,availability=None,plan_sha256=_hash(PLAN))
    for stage in STAGES:
        d=enact(stage,current,p['stages'][stage],stage,training=True)
        current=ROOT/(stage+'.json.gz')
        result['stage'].append(dict(name=stage,passed=stage_pass(d),**metrics(d)))
        if stage==STAGES[0]:
            still=enact('frozen-availability',SOURCE,p['stages'][stage],stage)
            result['availability']=dict(frozen=metrics(still),paired=paired(still,d))
        _write(RESULTS,result)
        if not stage_pass(d):
            return
    baseline=enact('held-entrance',SOURCE,p['held'],None,held=True)
    after=enact('held-carried',current,p['held'],None,held=True)
    result['held']=dict(entrance=metrics(baseline),earned=metrics(after),paired=paired(baseline,after))
    _write(RESULTS,result)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','run'))
    (seal if a.parse_args().stage=='seal' else run)()
