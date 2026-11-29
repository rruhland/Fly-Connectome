"""Online single-environment motor exploration with no counterfactual training rewind."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import tt199_joint_feedback as ordinary
from . import tt199_native_search as stock
from . import tt203_public_effect as optics
from . import tt203_full_courses as prior
from .tt84_installation_system import dataset
from .tt4_transfer_trial import _hash,_read,_write
from .tt54_training_speedups import enabled
from .tt37_opponent import draw

ROOT=Path('artifacts/tt208_single_stream');PLAN=ROOT/'protocol.json'; PRE=ROOT/'archive-protection.json'
PRACTICE=ROOT/'practice.json.gz';FROZEN=ROOT/'weights.json';OUT=ROOT/'held.json.gz'
MP,COURSE=ordinary.MP,ordinary.COURSE
SOURCE=ordinary.HELD;SIGMA=.38;AMP=.22;ETA=.12;MAX_COEF=.50;SHAPING=.7
N=12;SEED=208531924


def strength(note):
    return bool(note.get('chosen') is not None and note.get('robust',0)>=1)


def opportunity(note):
    return bool(-1.10<note['p'][1]<-.47 and not strength(note))


def protection_inventory(d):
    out={str(a):dict(ordinary_offers=0,eligible=0) for a in ('paid','miss')}
    for r in d['rows']:
        o=r['placements']['delivered'][:1]
        if not o:continue
        o=o[0]; start=o['far_contact']['time']; end=o['near_contact']['time'] if o['near_contact'] else len(r['actions'])*MP.DT
        notes=[n for n in r['searches'] if start<n['tick']*MP.DT<end and -1.10<n['p'][1]<-.47]
        if not notes:continue
        chosen='paid' if o['near_landed'] else 'miss';out[chosen]['ordinary_offers']+=1
        out[chosen]['eligible']+=opportunity(notes[0])
    return out


def seal():
    old=_read(prior.OUT);d=_read(SOURCE);base=ordinary.checked();r=_read(optics.OUT)
    if not old['complete'] or not r['summary']['opens_real_learning']:raise ValueError('Finish prior global control and optical observability first')
    used={x['id'] for x in [*base['practice'],*base['local_check']]}
    used.update(x['card']['id'] for x in base['held_full'])
    rows=list(dataset(d,first=True));rng=np.random.default_rng(SEED);acts=[]
    strata=[]
    for key,n in (('hard low/transition',5),('paid low/transition',4),('routine control',3)):
        def condition(row):
            if key=='hard low/transition':return not row['stock_landed'] and .975<=row['height']<=1.065 and abs(row['x'])<.33
            if key=='paid low/transition':return row['stock_landed'] and .989<=row['height']<=1.055 and .080<=abs(row['x'])<.31
            return row['stock_landed'] and 1.067<=row['height']<=1.18
        pool=[x for x in rows if x['id'] not in used and condition(x)]
        for k in rng.choice(len(pool),n,replace=False):
            x=pool[int(k)];used.add(x['id']);strata.append(dict(index=x['i'],role=key))
    assert len(strata)==N
    def card(i,role):
        c=d['cards'][i];x=dict(c,seed=int(rng.integers(1,2**30)),reply_seed=int(rng.integers(1,2**30)))
        return dict(card=x,shot=d['rows'][i]['shot'],index=i,role=role)
    schedule=[]
    for _ in range(2):
        raw=[(j,s) for j in range(3) for s in (-1,1)];schedule.extend(raw[int(ii)] for ii in rng.permutation(len(raw)))
    for j,o in enumerate(rng.permutation(N)):
        row=strata[int(o)];s,sgn=schedule[j];acts.append(dict(**card(row['index'],row['role']),direction=s,sign=sgn))
    independent=[i for i,c in enumerate(d['cards']) if c['id'] not in used]
    held=[card(int(i),'unfiltered held ordinary') for i in rng.choice(independent,5,replace=False)]
    refs=[SOURCE,Path(__file__),prior.OUT,optics.PLAN,optics.OUT,ordinary.PLAN,ordinary.SOURCE]
    schema=dict(schema='tt208-real-online-feedback-no-forks-1',sources={str(f):_hash(f) for f in refs},practice=acts,held=held,
        training='Each arm is one independent stock arena stream. Both start with exactly zero residual coefficients and fixed ordinary motor memory, and each sees once the same 12 separate new seeded original-body natural first-offer episodes, including failures. End a practice episode after its actual loss or actual next opponent near bounce, at most 225 clocks. No point or previously sampled state is rewound, no alternate probe is played inside a stream, and only an episode that already ended can update later actions. Both receive the same preassigned orthogonal +/- dose independent of all observed outcomes or draws. Reporter may compare streams, never a live learner.',
        policy='Raw standard stereo, encoders, issued reference and short public motion history. Allow action on first ordinary early search that does not establish a robust plan. Stop residual if a robust plan exists at that clock or becomes available on this arrival. Re-arm after observed outgoing or public refractory. Gripper and actual joint/force/slew limits unchanged. Hold signed perturbation through the one observed approach but compute fresh direct motor residual per control. No native geometry/outcome in the actor, no intercepted target/style/release index choice.',
        learning='Both read the real legal score and actual next reply when the practice segment ends, plus the same sampled practice-only camera trace. The control updates from real score+answer, only the signed learner uses the observed paid-direction movement too. Compare per-component innovations against weighted causal baselines from previous observed contexts in the same stream. Optical uncertainty contributes no synthetic reward. A first-order three-coordinate gradient update bounded to norm .50, no training on separate held run. Frozen motor memory blocks re-use so credit source is isolated.',
        gate='At least 4 actually different precontact probes and at least 3 measured echo rewards in signed arm, and no hidden simulator truth or duplicated training draw. If nonzero coefficients fit, compare frozen/no-exploration five actual unfiltered complete independent whole-law releases in both equal-dose arms. Promotion requires at least two wins and total +4 versus reward-only. No bare shaping score or extra touches counted as general return ability.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,schema);_write(PRE,dict(protocol=_hash(PLAN),first_note=protection_inventory(d)))


def checked():
    d=_read(PLAN)
    if any(_hash(Path(x))!=y for x,y in d['sources'].items()):raise ValueError('Sealed learning source changed')
    return d


class Online:
    def __init__(self,dense):
        self.dense=dense;self.alpha=np.zeros(3);self.known=[]
    def weights(self, *,direction=None,sign=0.):
        x=self.alpha.copy()
        if direction is not None:x[direction]+=sign*SIGMA
        return np.tensordot(x,ordinary.directions(),axes=1)
    def conditional(self,context,field):
        pairs=[(x[field],np.linalg.norm(np.asarray(x['cue'])-context)) for x in self.known if x.get(field) is not None]
        if not pairs:return .44 if field=='score' else .21
        vals,dist=np.array(pairs).T;near=np.argsort(dist)[:8];mass=np.exp(-.5*(dist[near]/1.35)**2)
        prior=.44 if field=='score' else .21
        return float((mass@vals[near]+1.45*prior)/(mass.sum()+1.45))
    def update(self,cue,score,observed,dir,sign,issued):
        before=self.alpha.copy();base_s=self.conditional(cue,'score');base_o=self.conditional(cue,'echo')
        plus=0. if (observed is None or not self.dense) else SHAPING*(observed-base_o)
        residual=float(np.clip(score-base_s+plus,-1.45,1.45));upd=0.
        if issued>=4:
            upd=ETA*float(sign)*residual
            self.alpha[dir]+=upd
            radius=np.linalg.norm(self.alpha)
            if radius>MAX_COEF:self.alpha*=MAX_COEF/radius
        self.known.append(dict(cue=np.asarray(cue,dtype=float).tolist(),score=score,echo=observed))
        return dict(prior=before.tolist(),after=self.alpha.tolist(),override_count=issued,
                    score_baseline=base_s,public_baseline=base_o,gradient=upd,
                    actual_score=score,actual_public_echo=observed,direction=dir,sign=sign)


class Limited(ordinary.History):
    def __init__(self,ready,owner):
        super().__init__(ready);self.owner=owner
    def choose(self,theta,F,gate,stock_u,safe):
        a=self.owner
        if safe:
            a.active=False;a.phase_latched=True
        if F is not None and gate>0 and not a.active and not a.phase_latched and a.notes and a.notes[-1]['tick']==a.current and opportunity(a.notes[-1]):
            a.active=True;a.phase_latched=True
            a.cue=np.r_[F[0,1:10],np.mean(F[:,10:13],axis=0)];a.cued_at=a.current
        if F is None or gate<=0 or safe or not a.active or a.current-a.cued_at>=24 or not np.any(theta):
            self.memory.fill(0.);return stock_u.copy()
        desired=AMP*gate*np.tanh(np.sum(theta*F,axis=1));self.memory=.57*desired+.43*self.memory
        return np.clip(stock_u+self.memory,-.8,.8)


class Actor(ordinary.Feedback):
    def begin(self):
        super().begin();self.hist=Limited(self.ready,self);self.active=False;self.phase_latched=False;self.cue=None;self.cued_at=-100
        self.current=0;self.outbound=False
    def step(self,tick,eye,x,q,ref,base):
        self.current=tick
        if x is not None and x[4]>.9:
            self.active=False; self.phase_latched=False
        return super().step(tick,eye,x,q,ref,base)


def assess_once(a,actor,raw,cam,rig,row,theta,donors):
    c=row['card'];a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);actor.theta=theta;actor.begin()
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,COURSE.OPTIC)
    sensor=optics.Burst(rig,MP.BladeIK(a));ref=actor.ready.copy();seen=False;sent=[];cue=None;phase=None
    for tick in range(225):
        demanded=sensor.wants(tick);frame=cam.capture() if demanded or tick%2==0 else None
        q=a.joints
        if demanded:sensor.acquire(tick,frame,q)
        x=MP.observed(eye,tick,frame if tick%2==0 else None,q)
        u,ref,seen,done=stock.command(a,raw,actor,eye,tick,x,ref,seen);sent.append(u)
        if cue is None and actor.cue is not None:cue=actor.cue.copy();phase=actor.cued_at
        if done or a.rival_returns>=2:break
    obs,kind=sensor.report();echo=optics.by_pv(obs,donors)
    p=a.point_placements();expected=tuple(z['target']==list(draw(c,j,'random',None)[0]) and z['draw']=='random' for j,z in enumerate(p['requested']))
    if not all(expected):raise ValueError('Changed normal continuous opponent law')
    m=stock.offered(p);actual=[x for x in actor.features_log if x['changed']]
    if m['touch']:
        at=p['delivered'][0]['near_contact']['time'];pre=[x for x in actual if x['tick']*MP.DT<at]
    else:pre=actual
    return dict(**m,actions=sent,events=a.events.copy(),placements=p,observed_effect=obs,echo_kind=kind,echo=echo,
                physics_offer=bool(p['delivered']),photos=sensor.photos,public_cue=None if cue is None else cue.tolist(),phase=phase,
                issued_precontact=len(pre),actual_residuals=pre)


def practice():
    p=checked();home=_read(ordinary.SOURCE)['ready'];matrices={}
    result=_read(PRACTICE) if PRACTICE.exists() else dict(protocol=_hash(PLAN),streams={},complete=False)
    if result['protocol']!=_hash(PLAN) or result.get('pending'):
        raise ValueError('Changed practice ledger or interrupted actual episode. Do not rewind a used physical draw.')
    donors=optics.donations({r['card']['id'] for r in p['practice']+p['held']})
    for dense in (False,True):
        tag='signed' if dense else 'reward';record=result['streams'].setdefault(tag,[]);agent=Online(dense)
        for saved,row in zip(record,p['practice'][:len(record)],strict=True):
            a=saved['receipt'];z=None
            if saved['card']!=row['card']:raise ValueError('Actual chronological experience changed')
            if a['public_cue'] is not None:
                z=agent.update(np.asarray(a['public_cue']),stock.utility(a),a['echo'],row['direction'],row['sign'],a['issued_precontact'])
            if z!=saved['update']:raise ValueError('Stored online update does not reconstruct')
        now=process_time()
        with enabled(),MP.centered(home),patch.object(ordinary,'Feedback',Actor):
            a=MP.arena();actor,raw,cam,rig=stock.resources(a,home,[x['card'] for x in p['practice']])
            try:
                for row in p['practice'][len(record):]:
                    result['pending']=dict(arm=tag,release=row['card']['id']);_write(PRACTICE,result)
                    k,s=row['direction'],row['sign'];r=assess_once(a,actor,raw,cam,rig,row,agent.weights(direction=k,sign=s),donors)
                    train=None
                    if r['public_cue'] is not None:
                        train=agent.update(np.asarray(r['public_cue']),stock.utility(r),r['echo'],k,s,r['issued_precontact'])
                    record.append(dict(card=row['card'],receipt=r,update=train));result.pop('pending');_write(PRACTICE,result)
                    print('TT208',tag,row['card']['id'],r['paid'],r['answered'],r['issued_precontact'],r['echo'],
                           None if train is None else train['gradient'],flush=True)
            finally:
                actor.close()
                if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
                cam.close();a.close()
        matrices[tag]=agent.weights().tolist();result[tag+'_cpu_s']=process_time()-now
    active=[r['receipt'] for r in result['streams']['signed'] if r['receipt']['issued_precontact']>=4]
    gate=len(active)>=4 and sum(x['echo'] is not None for x in active)>=3 and np.any(np.asarray(matrices['signed']))
    result.update(complete=True,eligible_signed=len(active),allows_held=bool(gate));_write(PRACTICE,result)
    _write(FROZEN,dict(protocol=_hash(PLAN),practice=_hash(PRACTICE),**matrices,held_permission=bool(gate)))


def held():
    p=checked();fit=_read(FROZEN);source=_read(ordinary.SOURCE);ready=source['ready']
    if not fit['held_permission'] or fit['practice']!=_hash(PRACTICE):raise ValueError('Not enough causal online practice')
    result=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),fit=_hash(FROZEN),rows=[])
    with enabled(),MP.centered(ready),patch.object(ordinary,'Feedback',Actor):
        a=MP.arena();actor,raw,cam,rig=stock.resources(a,ready,[r['card'] for r in p['held']])
        try:
            for j,x in enumerate(p['held'][len(result['rows']):],len(result['rows'])):
                row={}; order=('reward','signed') if j%2==0 else ('signed','reward')
                for tag in order:
                    actor.theta=np.asarray(fit[tag]);c=x['card']
                    g=MP.play(a,cam,rig,*actor.limits,ready,c,x['shot'],raw,actor,COURSE.OPTIC,'frozen',240)
                    if any(z['draw']!='random' or z['target']!=list(draw(c,k,'random',None)[0]) for k,z in enumerate(g['placements']['requested'])):
                        raise ValueError('Opponent law changed')
                    g['actuated']=[q for q in actor.features_log if q['changed']];row[tag]=g
                result['rows'].append(dict(card=x['card'],arms=row));result['complete']=len(result['rows'])==len(p['held']);_write(OUT,result)
                print('TT208 held',x['card']['id'],[row[k]['score']['learner'] for k in ('reward','signed')],flush=True)
        finally:
            actor.close()
            if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
            cam.close();a.close()
    delta=[r['arms']['signed']['score']['learner']-r['arms']['reward']['score']['learner'] for r in result['rows']]
    result['delta']=delta;result['advance']=bool(result['complete'] and sum(x>0 for x in delta)>=2 and sum(delta)>=4);_write(OUT,result)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','practice','held'));globals()[a.parse_args().stage]()
