"""Learn from independently struck ninth balls after the same eight earned returns."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from multiprocessing import Value
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt437_terminal_learning as prior
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt438_ninth_ball_family')
PLAN=ROOT/'protocol.json'
ACQ=ROOT/'practice.json.gz'
MODEL=ROOT/'checkpoint.json'
T=prior.course
C,MP,DT=T.C,T.MP,T.MP.DT
RNG=4381203
CUT=736
LEG=8
N_TRAIN=6
N_HELD=12
BASE=prior.START/'held-trained.json.gz'
RULE=C.central_draw
SCALE=np.array([.18,.10,.09,.48])
ROLES=('empty','cold','warm')
WIDTH=1.30
PRIOR_MASS=.82
MIN_ADV=.055


def prior_observations():
    p=_read(prior.ROOT/'practice.json');m=_read(prior.ROOT/'model.json')
    menu=np.array([[0.,0.,0.,0.,0.],[-.42,0.,0.,0.,0.],[.42,0.,0.,0.,0.],m['lessons'][0]['delta'],m['lessons'][1]['delta']])
    a=[]
    for l,h in zip(m['lessons'],p['history'][:2],strict=True):
        yes=[]
        for v in menu:
            t=next((a for a in h['trials'] if np.allclose(v,a['delta'],atol=1e-10,rtol=0.)),None)
            yes.append(None if t is None else dict(power=bool(t['value'][0]),paid=bool(t['value'][1])))
        a.append(dict(key=l['key'],grades=yes,leg=h['leg'],evidence='actual exact TT437 prior'))
    return menu,a


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=y for x,y in p['pins'].items()):raise ValueError('Changed original source, intervention or episode law')
        return p
    d=_read(BASE);r=d['rows'][0];c=d['cards'][0];state_time=CUT*DT
    if c['id']!=15386 or r['score']['learner']!=8 or r['placements']['requested'][LEG]['time_s']<=state_time:
        raise ValueError('Not the strictly original start with eight earned returns and future ninth request')
    ref=np.array(r['placements']['requested'][LEG]['target']);used={c['seed'],c['reply_seed']}
    for f in T.G.manifests(before=438):
        for b in T.G.fresh.records(_read(f)):
            used.update(b[k] for k in ('seed','reply_seed') if isinstance(b.get(k),int))
    rng=np.random.default_rng(RNG)
    def rs():
        while (s:=int(rng.integers(1,2**30))) in used:continue
        used.add(s);return s
    sample=[]
    for _ in range(180):
        request,reply=rs(),rs();v=np.asarray(RULE(dict(c,reply_seed=request),LEG))
        sample.append(dict(request_seed=request,later_reply_seed=reply,target=v.tolist(),target_distance=float(np.linalg.norm((v-ref)/SCALE))))
    sample.sort(key=lambda v:v['target_distance']);dockets={'practice':[],'held':[]}
    for name,idx in zip(('near','middle','far'),np.array_split(np.arange(len(sample)),3),strict=True):
        for j,s in enumerate(rng.choice(idx,N_TRAIN//3+N_HELD//3,replace=False)):
            k='practice' if j<N_TRAIN//3 else 'held';dockets[k].append(dict(sample[s],stratum=name))
    for k,rows in dockets.items():
        rng.shuffle(rows)
        for j,b in enumerate(rows):b['trial']=j;b['role']=k
    menu,e=prior_observations();ROOT.mkdir(parents=True,exist_ok=True)
    pins=(Path(__file__),Path(prior.__file__),Path(T.__file__),BASE,prior.SEED_MAP,prior.ROOT/'model.json',prior.ROOT/'practice.json',
          prior.ROOT/'protocol.json',C.MODEL,C.core.ATLAS,T.G.COURSE.OPTIC)
    p=dict(schema='tt438-native-ninth-reply-family',seed=RNG,origin=c,snapshot_clock=CUT,alter_after_leg=LEG,
           menu=menu.tolist(),prior=e,dockets=dockets,pins={str(f):_hash(f) for f in pins},
           opponent='Continue one true native point after replaying the unmodified physical original G5 prefix. Neither player views '
           'the laboratory RNG. At the normal far partner request call only, use independently reserved ordinary TT399 RNG for '
           'the ninth shot and a separate independent seed for remaining legs. No changes to the first eight shots, physics, '
           'partner reach atlas, refusal, legal scoring, motors or issued earlier near commands. Do not resample failed offers.',
           learning='Five shared physically enacted direct correction vectors, one zero, drawn from signed yaw and actually paid prior '
           'yaw+elbow proposals. Learn relative return value locally from early public camera/body cue. Cold and warm use the '
           'same measured candidates and outcomes. Warm also uses the two TT437 same-flight training successes as weak matched '
           'evidence. This tests prior outcome information, not an unavailable-action advantage or improvement versus unguided '
           'action discovery. Audit a prequential ordering of these already physically measured options by earlier evidence only.',
           evaluation='Compare empty G5, cold and warm on all twelve different ninth/later RNG allocations. Judge first-eight parity, '
           'actual available/undelivered ninth, exact paired ninth return and powered answer, and every later playable outcome to '
           'native termination. The test is conditional on one original successful prefix, not independent new launch performance.')
    _write(PLAN,p);print('TT438 sealed',[(k,[(q['trial'],q['stratum'],q['request_seed']) for q in x]) for k,x in dockets.items()],flush=True);return p


DRAW_CASE=None


def lottery(card,leg):
    v=DRAW_CASE
    if v is None or leg<LEG:return RULE(card,leg)
    return RULE(dict(card,reply_seed=v['request_seed'] if leg==LEG else v['later_reply_seed']),leg)


def grade(events,placements):
    score=MP.audit(events,opening_side=1);offers={o['leg']:o for o in placements['delivered']};far=Counter()
    for j,v in enumerate(placements['requested']):
        if v['leg'] in offers:continue
        cap=placements['requested'][j+1]['time_s'] if j+1<len(placements['requested']) else np.inf
        did_feed=any(e['kind']=='legal_return' and e['side']==1 and v['time_s']<=e['time']<cap for e in events)
        far['eligible_far_failure' if did_feed else 'without_legal_feed']+=1
    actual=offers.get(LEG)
    f=lambda o: C.mixed.h.arrival(events,o)
    if len(offers)!=score['opponent'] or sum(bool(o['near_landed']) for o in offers.values())!=score['learner']:
        raise ValueError('Independent native ledger disagrees with actual delivered offers')
    return dict(own=score['learner'],far=score['opponent'],ninth=f(actual) if actual else None,
             paid=bool(actual and actual['near_landed']),power=bool(actual and actual['near_landed'] and LEG+1 in offers),
             touched=bool(actual and actual['near_contact']), first_deliveries=[f(offers[j]) for j in range(LEG) if j in offers],
             far_failure=dict(far),terminal=events[-1]['kind'],terminal_detail=events[-1])


def features(a,x,q,ref):
    return prior.local.key(x,q,ref,a.prev_q)


def values(menu,data,x,external=()):
    """Paired local pay advantage, not a predicted ball or an action rollout."""
    e=np.zeros(len(menu));mass=np.zeros(len(menu));count=np.zeros(len(menu),int)
    for choose,weight in [(d,1.) for d in data]+[(d,PRIOR_MASS) for d in external]:
        if choose['key'] is None:continue
        d=float(np.linalg.norm(x-np.asarray(choose['key'])))
        w=weight*np.exp(-.5*(d/WIDTH)**2)*min(1.,max(0.,(3.5-d)/1.6))
        gs=choose['grades'];ref=gs[0]
        if ref is None or w<=1e-9:continue
        # Real powered answer is decisive. Preserve an already legal but unpowered return, too.
        f=lambda y: float(y['power'])+.28*float(y['paid'])
        for j,v in enumerate(gs):
            if v is None:continue
            e[j]+=w*(f(v)-f(ref));mass[j]+=w;count[j]+=1
    score=e/(mass+.76);rank=np.argsort(-score+np.arange(len(menu))*1e-10).tolist();best=rank[0]
    return score,best if score[best]>=MIN_ADV and mass[best]>=.28 else 0,rank,count


class Player(T.old.Feedback):
    def __init__(self,weights,menu,model=None,role='empty'):
        super().__init__(weights);self.init=np.array(weights).reshape(T.SHAPE).copy();self.menu=menu
        self.model=model;self.role=role;self.choice=[];self.one=None
    def command(self,x,q,ref,stride,lo,hi):
        if not self.latched and T.old.can_latch(x):
            k=features(self,x,q,ref); scores=np.zeros(len(self.menu));choice=0
            if self.one is not None:choice=self.one;self.one=None
            elif self.model and self.role!='empty':
                evidence=self.model['prior'] if self.role=='warm' else ()
                scores,choice,_,_=values(self.menu,self.model['new'],k,evidence)
            self.w=self.init.copy();self.w[:3]+=self.menu[choice];self.choice.append(dict(tick=self.t+1,key=k.tolist(),
                           camera=x.tolist(),q=q.tolist(),ref=ref.tolist(),action=int(choice),relative_score=scores.tolist()))
        return super().command(x,q,ref,stride,lo,hi)


class Fork:
    def __init__(self,snapshot,learner):self.s=snapshot;self.actor=deepcopy(learner)
    def restore(self,a,rig):
        eye,packet=self.s.restore(a,rig);return eye,packet,deepcopy(self.actor)


def prefix(world,p):
    a,res=world[:2];cam,rig,stride,lo,hi=res;r=_read(BASE)['rows'][0];c=p['origin']
    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);eye=MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=MP.LearnedOptics(eye.eye,T.G.COURSE.OPTIC)
    u=np.asarray(_read(prior.SEED_MAP)['weights']);actor=Player(u,np.asarray(p['menu']));ref=actor.home.copy();rows=[]
    for j in range(CUT+1):
        q=a.joints.copy();x=MP.observed(eye,j,cam.capture() if j%2==0 else None,q)
        old=r['tt386']['sensor'][j]
        if q.tolist()!=old[2] or (None if x is None else x.tolist())!=old[1] or not np.allclose(ref,old[3],rtol=0,atol=1e-12):
            raise ValueError(f'Unchanged real original camera/body prefix differs at {j}')
        if j==CUT:break
        z,_,_=actor.command(x,q,ref,stride,lo,hi);rows.append(z.tolist())
        tr=a.exchange(z,MP.FAR_COMMAND);ref=np.clip(ref+z*stride,lo,hi)
        if tr[2] or tr[3]:raise ValueError('Real seed point ended before the scheduled fork')
    expected=[e for e in r['events'] if e['time']<=a.data.time+1e-9]
    if rows!=r['actions'][:CUT] or digest_json(a.events)!=digest_json(expected) or len(a.partner.requests)!=LEG:
        raise ValueError('Original signed or native prefix does not protect the previous eight receipts')
    record=dict(preceding_action_sha256=digest_json(rows),preceding_event_sha256=digest_json(a.events),
                requests=a.partner.requests.copy(),time=a.data.time,earlier_commands=len(rows),done=False,source_sha256=_hash(BASE))
    snap=prior.local.batch.Snapshot(a,eye,rig,dict(tick=j,x=x,q=q,ref=ref.copy()))
    return Fork(snap,actor),r,record


def execute(w,snap,role,model=None,probe=None,scout=False,short=False):
    a,res=w[:2];cam,rig,stride,lo,hi=res;eye,p,actor=snap.restore(a,rig);ref=p['ref'].copy();start=p['tick'];actor.model=model;actor.role=role;actor.one=probe
    log=[];result=None;local_fork=None;stop='native_bound';sent_own=bool(a.events);prior_choices=len(actor.choice)
    for j in range(start,a.max_steps):
        q,x=(p['q'],p['x']) if j==start else (a.joints.copy(),None)
        if j!=start:x=MP.observed(eye,j,cam.capture() if j%2==0 else None,q)
        if scout and not actor.latched and T.old.can_latch(x):
            # This checkpoint is caused only by the ordinary visible receive. Native
            # grade later confirms that the cue belonged to the newly drawn ninth.
            local_fork=Fork(prior.local.batch.Snapshot(a,eye,rig,dict(tick=j,x=x.copy(),q=q.copy(),ref=ref.copy())),actor)
            stop='public_cue';break
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        log.append(dict(tick=j,u=u.tolist(),camera=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        tr=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        e=tr[-1]['events']
        if tr[2] or tr[3] or any(o['kind']=='point' for o in e):stop='native_terminal';break
        if short and any(o['kind']=='legal_return' and o['side']==-1 for o in e) and len(a.point_placements()['delivered'])>LEG+1:
            stop='tenth_delivered';break
    placements=a.point_placements();events=a.events.copy()
    if stop=='public_cue':
        k=features(actor,x,q,ref)
        return dict(stop=stop,clock=j,key=k.tolist(),camera=x.tolist(),q=q.tolist(),ref=ref.tolist(),controls=log),local_fork
    out=grade(events,placements);out.update(stop=stop,actions=[v['u'] for v in log],sensor=log,choices=actor.choice[prior_choices:],
        commands_started_at=start,events=events,placements=placements,cpu_s=0.)
    return out,None


def check_prior(row,reference,case):
    old=reference['placements'];new=row['placements'];ev=row['events']
    if digest_json(new['delivered'][:LEG])!=digest_json(old['delivered'][:LEG]) or digest_json(new['requested'][:LEG])!=digest_json(old['requested'][:LEG]):
        raise ValueError('First eight physically earned receipts or targets changed')
    if len(new['requested'])<=LEG or not np.array_equal(new['requested'][LEG]['target'],case['target']):
        raise ValueError('Missing, substituted or wrong conditional actual invitation')
    q=new['requested'][LEG]['time_s']; prev=reference['events'];
    if digest_json([e for e in ev if e['time']<=q+1e-10])!=digest_json([e for e in prev if e['time']<=q+1e-10]):
        raise ValueError('Physical event trace disagreed before the forked far request')
    if any(v['target']!=list(lottery(reference['placements']['card'],v['leg'])) for v in new['requested']):
        raise ValueError('Later opponent requests not computed from preserved lawful draw')


def train(w,shadow,p,source):
    global DRAW_CASE
    data=_read(ACQ) if ACQ.exists() else dict(protocol=_hash(PLAN),rows=[])
    assigned=p['dockets']['practice'];menu=np.asarray(p['menu'])
    if data['protocol']!=_hash(PLAN) or [r['invitation'] for r in data['rows']]!=assigned[:len(data['rows'])]:
        raise ValueError('Changed prospective acquisition order')
    for q in assigned[len(data['rows']):]:
        start=process_time();DRAW_CASE=q;scout,f=execute(w,shadow,'empty',scout=True);ways=[];model_prior=[r['lesson'] for r in data['rows']]
        if f is None:
            check_prior(scout,source,q);lesson=dict(key=None,grades=[None]*len(menu));ordering={};hygiene=scout
        else:
            k=np.asarray(scout['key']);ordering={}
            # Turn-of-play cue is acquired before any branch from this physical offer.
            for role in ('cold','warm'):
                z,_,ordered,_=values(menu,model_prior,k,p['prior'] if role=='warm' else ())
                ordering[role]=ordered;ordering[role+'_score']=z.tolist()
            for j in range(len(menu)):
                r,_=execute(w,f,'empty',probe=j,short=True);check_prior(r,source,q);ways.append(dict(action=j,**r))
            if len({r['ninth'] for r in ways})!=1:raise ValueError('Practice controls no longer share the same actual arrival')
            lesson=dict(key=scout['key'],grades=[dict(paid=r['paid'],power=r['power']) for r in ways] if ways[0]['ninth'] else [None]*len(menu));hygiene=None
        data['rows'].append(dict(invitation=q,lesson=lesson,selection_order=ordering,scout=scout if f else None,
                                 no_usable_cue=hygiene,branches=ways,cpu_s=process_time()-start))
        _write(ACQ,data);print('TT438 real practice',q['trial'],q['stratum'],[(r['paid'],r['power'],r['stop']) for r in ways] if ways else scout['stop'],flush=True)
    m=dict(protocol=_hash(PLAN),practice=_hash(ACQ),menu=p['menu'],prior=p['prior'],new=[r['lesson'] for r in data['rows']])
    if MODEL.exists() and _read(MODEL)!=m:raise ValueError('Fitted body change no longer matches causal training')
    if not MODEL.exists():_write(MODEL,m)
    DRAW_CASE=None;return m


def exam(w,shadow,p,source,model):
    global DRAW_CASE
    assigned=p['dockets']['held']
    for role in ROLES:
        f=ROOT/f'held-{role}.json.gz';z=_read(f) if f.exists() else dict(protocol=_hash(PLAN),model=_hash(MODEL),rows=[])
        if z['protocol']!=_hash(PLAN) or z['model']!=_hash(MODEL) or [v['invitation'] for v in z['rows']]!=assigned[:len(z['rows'])]:
            raise ValueError('Held RNG or frozen role changed')
        for q in assigned[len(z['rows']):]:
            start=process_time();DRAW_CASE=q;r,_=execute(w,shadow,role,model=model);check_prior(r,source,q);r['cpu_s']=process_time()-start
            z['rows'].append(dict(invitation=q,**r));_write(f,z)
            print('TT438 held',role,q['trial'],q['stratum'],r['own'],r['far'],r['paid'],r['power'],flush=True)
    DRAW_CASE=None


def summary():
    p=seal();a=_read(ACQ);m=_read(MODEL);t={k:_read(ROOT/f'held-{k}.json.gz')['rows'] for k in ROLES};stats={};pairs=[]
    if any([z['invitation'] for z in a]!=p['dockets']['held'] for a in t.values()):raise ValueError('Incomplete all-assigned held physics')
    for k,l in t.items():
        b=Counter();own=[];grades=Counter();sectors={s:Counter() for s in ('near','middle','far')};modes=Counter()
        for r in l:
            b.update(r['far_failure']);own.append(r['own']-LEG);c=sectors[r['invitation']['stratum']]
            c['assigned']+=1;c['arrived']+=bool(r['ninth']);c['paid']+=r['paid'];c['powered']+=r['power']
            grades[r['terminal']]+=1;modes.update(v['action'] for v in r['choices'])
        stats[k]=dict(n=len(l),actual_ninth=sum(bool(r['ninth']) for r in l),ninth_legal=sum(r['paid'] for r in l),ninth_power=sum(r['power'] for r in l),
           post_prefix_own=own,total_after_eight=sum(own),median_after_eight=float(np.median(own)),at_least_ten_total=sum(v>=2 for v in own),
           at_least_fifteen_total=sum(v>=7 for v in own),max_total=max(own)+LEG, physically_delivered_after_eight=sum(r['far']-LEG for r in l),
           requests=dict(b),native_terminal_kinds=dict(grades),strata={s:dict(v) for s,v in sectors.items()},correction_choices={str(a):b for a,b in modes.items()})
    for i,seq in enumerate(zip(*(t[k] for k in ROLES),strict=True)):
        if len({r['ninth'] for r in seq})!=1:raise ValueError('Called a changed held arrival a causal matched offer')
        baseline=seq[0];actual=next((d for d in baseline['placements']['delivered'] if d['leg']==LEG),None)
        c=[r['choices'][0] if r['choices'] else None for r in seq];near=c[0]
        pairs.append(dict(invitation=p['dockets']['held'][i],actual_ninth=baseline['ninth'],paid=[r['paid'] for r in seq],
            power=[r['power'] for r in seq],score=[(r['own'],r['far']) for r in seq],first_choices=c,
            attained_key_dist_to_prior=[float(np.linalg.norm(np.array(near['key'])-z['key'])) for z in p['prior']] if near else None,
            actual_receive_line=actual['receive_line'] if actual else None,
            native_outcomes=[r['terminal_detail'] for r in seq]))
    cost={k:Counter() for k in ('cold','warm')};details=[]
    for r in a['rows']:
        d={};q=r['invitation'];truth=r['lesson']['grades'];rows=r['branches']
        for v,c in cost.items():
            c['assigned']+=1;c['actual_ninth']+=bool(rows and rows[0]['ninth']);c['zero_already_answered']+=bool(truth[0] and truth[0]['power'])
            order=[i for i in r['selection_order'].get(v,[]) if i];first=None
            if rows and rows[0]['ninth'] and not truth[0]['power']:
                first=next((j+1 for j,i in enumerate(order) if truth[i]['power']),None)
            c['new_in_one']+=first==1;c['new_in_two']+=bool(first and first<=2);c['new_any']+=first is not None;d[v]=first
        details.append(dict(trial=q['trial'],first_new_powered_proposal=d))
    out=dict(protocol=_hash(PLAN),checkpoint=_hash(MODEL),acquisition_sha256=_hash(ACQ),held=stats,exact_pairs=pairs,
             early_acquisition_cost={k:dict(v) for k,v in cost.items()},acquisition_order_per_invitation=details,
             nth_role_order=ROLES)
    _write(ROOT/'results.json',out);print('TT438 results',stats,'acquisition cost',{k:dict(v) for k,v in cost.items()},flush=True);return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','run','report'));p.add_argument('--core',type=int,default=0);a=p.parse_args();s=seal()
    if a.stage=='run':
        T.world_init([a.core],Value('i',0));w=T.WORLD
        with patch.object(C.core,'draw',lottery):
            state,original,receipt=prefix(w,s)
            f=ROOT/'prefix.json';
            if not f.exists():_write(f,receipt)
            elif _read(f)!=receipt:raise ValueError('Recreated different physical checkpoint')
            mdl=train(w,state,s,original);exam(w,state,s,original,mdl)
        summary()
    elif a.stage=='report':summary()
