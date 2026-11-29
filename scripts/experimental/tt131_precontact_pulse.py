"""Earn short pre-contact motor options on matched native random offers."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt46_continuous_season as season
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card,opening_candidates
from .tt37_opponent import draw
from .tt37_opponent_audit import guarded
from .tt39_carry_joints import Carried
from .tt39_opportunity_map import projected_height
from .tt40_long_low import same_trace
from .tt4_transfer_trial import _hash,_read,_write
from .tt54_training_speedups import enabled
from .tt41_shallow_grip import GripClearance

course=season.course
mpc=course.mpc
ROOT=Path('artifacts/tt131_precontact_pulse')
PLAN=ROOT/'protocol.json'
TIMING=ROOT/'timing.json'
PROBE=ROOT/'probe.json.gz'
GAMES=ROOT/'games.json.gz'
VERIFY=ROOT/'verification.json'
CARRY=Path('artifacts/tt111_fresh_continuation/live-96.json.gz')
CARRY_NPZ=CARRY.with_suffix('').with_suffix('.npz')
CLOCK_SOURCE=Path('artifacts/tt126_far_reversal/clock.json.gz')
FEEDS=Path('/tmp/tt25-rallies.json')
DT=mpc.DT
HANDOFF_Y=1.48
LEAD=.100
PULSE_TICKS=4
LEASE_TICKS=12
MAX_REF=.125
ACT={
    'stock':np.zeros(6),
    'elbow':np.array([0.,0.,.50,-.16,0.,0.]),
    'wrist':np.array([0.,0.,.10,-.55,0.,0.]),
}
SCALE=np.array([.25,.28,.20,.70,1.10,1.45,.09,.14,.10])


class Clock:
    """One decision per visible outbound track, no game or referee state."""

    def __init__(self):
        self.armed=False
        self.opportunities=0

    def update(self,tick,x,stamp):
        if x is None:return None
        if x[4]<-.88:
            self.armed=False
            return None
        if x[4]>.95 and -.90<x[1]<.46:
            self.armed=True
        if (not self.armed or stamp is None or tick*DT-stamp>.052
                or x[4]<.95 or not .55<x[1]<1.48):
            return None
        eta=(HANDOFF_Y-x[1])/x[4]
        if not 0.<=eta<=LEAD:return None
        self.armed=False
        self.opportunities+=1
        return float(eta)


def timing():
    d=_read(CLOCK_SOURCE)
    if not d['complete']:raise ValueError('Incomplete timing-only archive')
    items=[]
    for r in d['rows']:
        clock=Clock()
        marked=[]
        far=[e for e in r['events'] if e['kind']=='contact' and e.get('side')==-1]
        for f in r['frames']:
            eta=clock.update(f['t'],f['standard'],f['standard_clock'])
            if eta is not None:marked.append((f['t'],eta))
        for j,k in enumerate(far):
            lower=-1. if not j else far[j-1]['time']+.20
            ready=next((t for t,eta in marked if lower<t*DT<=k['time']+.12),None)
            items.append(dict(id=r['id'],leg=j,trigger_tick=ready,true_far_s=k['time'],
                              lead_ms=None if ready is None else (k['time']-ready*DT)*1000))
    known=[r['lead_ms'] for r in items if r['lead_ms'] is not None]
    ans=dict(source=_hash(CLOCK_SOURCE),hits=len(items),armed=len(known),timely=sum(t>0 for t in known),
             median_lead_ms=float(np.median(known)),lead_30_to_180_ms=sum(30.<=t<=180. for t in known),rows=items)
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(TIMING,ans)
    return ans


def plan():
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists():
        d=_read(PLAN)
        if any(_hash(Path(p))!=h for p,h in d['inputs'].items()):
            raise ValueError('Changed actuator, fields, carry or openings')
        return d
    old=_read(CARRY)
    lineage=_read(Path('artifacts/tt111_fresh_continuation/course.json'))
    reserve={r['id'] for r in old['cards']}|set(lineage['exclude'])
    reserve|={r['id'] for r in _read(CLOCK_SOURCE)['rows']}
    reserve|={4322,7398,8302,14843,7812,3786,6411,11884,9550,15665,10544,
              10762,15541,13344,5212,12246,11886}
    for f,keys in (
            ('artifacts/tt119_short_experience/protocol.json',('assessment',)),
            ('artifacts/tt124_contact_curriculum/regulation.protocol.json',('cards',)),
            ('artifacts/tt106_self_course/protocol.json',('train','held')),
            ('artifacts/tt106_self_course/pilot.protocol.json',('cards',)),
            ('artifacts/tt114_coupled_receiver/protocol.json',('practice','games','scouts')),
            ('artifacts/tt127_clamp_continuation/protocol.json',()),
            ('artifacts/tt126_far_reversal/games.protocol.json',('cards',))):
        p=Path(f)
        if p.exists():
            dd=_read(p)
            for k in keys:reserve|={r['id'] for r in dd.get(k,[]) if isinstance(r,dict) and 'id' in r}
            if 'releases' in dd:reserve|=set(dd['releases'])
    for path in (mpc.BANK,course.PRACTICE):
        reserve|={r['card']['id'] for r in _read(path.with_suffix('.json'))['practice']}
    shots=mpc.measured_launches(FEEDS)
    possible=sorted({r['id'] for r in opening_candidates(shots)}-reserve)
    rng=np.random.default_rng(1313957)
    chosen=rng.choice(possible,18,replace=False)
    def make(i,j):
        return dict(card(int(i),'full',j,int(rng.integers(1,2**30))),profile='reach',opening='random',
                    reply_seed=int(rng.integers(1,2**30)))
    train=[dict(id=int(i),opportunity=j%2,draws=[make(i,2*j),make(i,2*j+1)])
           for j,i in enumerate(chosen[:6])]
    test=[make(i,j+12) for j,i in enumerate(chosen[6:])]
    d=dict(schema='tt131-paired-precontact-pulses-1',inputs={str(p):_hash(p) for p in
                (CARRY,CARRY_NPZ,FEEDS,mpc.BANK,course.OPTIC,course.PRACTICE)},
           training=train,games=test,exclude=sorted(reserve),clock=dict(y=HANDOFF_Y,lead=LEAD),
           movement=dict(pulse=PULSE_TICKS,lease=LEASE_TICKS,max_offset_rad=MAX_REF,
                         options={k:v.tolist() for k,v in ACT.items()}),
           rule='Each short acquisition attempt uses the same measured launch and drawn opponent for every arm. '
                'Two independent full law draws on each release. Target the declared first or following opportunity, '
                'hold regular memory and late controller exactly fixed and record actual paired first legality/answer. '
                'No pulses on any other acquisition leg. A gain on two physical releases with losses smaller than gains '
                'and no routine loss opens twelve independent, unfiltered, complete paired games. The unchanged '
                'actor, contextual pupil and randomized activation-matched reader each learn from their own legal plays. '
                'Game outcomes append only after they occur. Only public transverse and longitudinal outgoing trajectory '
                'and the measured issued and attained body determine the actual option.')
    _write(PLAN,d)
    return d


def cue(x,q,ref,eta):
    return np.r_[x,eta,q[2]-ref[2],q[3]-ref[3]]


class Values:
    """Shrunk nearest-context action-effect estimate and small earned corrections."""

    def __init__(self,paired=(),online=()):
        self.paired=list(paired)
        self.online=list(online)
        self.allowed=tuple(k for k in ('elbow','wrist') if any(k in v['gain'] for v in self.paired))

    def choice(self,value):
        values={}
        for arm in ('elbow','wrist'):
            bits=[r for r in self.paired if arm in r['gain']]
            if not bits:continue
            x=np.asarray([b['cue'] for b in bits])
            d=np.sqrt(np.mean(((x-value)/SCALE)**2,axis=1))
            use=d<=1.18
            if len({b['id'] for b,k in zip(bits,use) if k})<2:continue
            w=np.exp(-1.35*d[use]**2)
            r=[b for b,k in zip(bits,use) if k]
            gain=np.array([a['gain'][arm] for a in r])
            base=float(w@np.array([a['stock'] for a in r])/w.sum())
            # A positive local effect must have actually occurred on at least
            # two releases, not be inferred from one long favorable rally.
            if len({a['id'] for a,g in zip(r,gain) if g>0})<2:continue
            n=float(w.sum())+1.35
            y=w@gain
            for v in self.online[-96:]:
                if v['arm']!=arm:continue
                dd=float(np.mean(((np.asarray(v['cue'])-value)/SCALE)**2))
                if dd>1.18**2:continue
                k=.23*np.exp(-dd)
                y+=k*(v['legal']-v['baseline']);n+=k
            values[arm]=(float(y/n),base)
        if not values:return 'stock',0.,1.
        name=max(values,key=values.get)
        result,b=values[name]
        return (name if result>.055 else 'stock'),result,b


class Player(season.Player):
    def __init__(self,*args,mode,limits,val=None,opportunity=None,rng=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.mode,self.limits,self.val=mode,limits,val
        self.selected=opportunity
        self.coin=np.random.default_rng(131) if rng is None else rng

    def begin(self):
        super().begin()
        self.eyeclock=Clock()
        self.proposed=[]
        self.pulse=None

    def step(self,tick,eye,x,q,reference,base):
        desired=super().step(tick,eye,x,q,reference,base)
        stamp=eye.latest.time if eye.latest is not None else None
        eta=self.eyeclock.update(tick,x,stamp)
        # Desire is still computed by normal MPC. A pulse never supersedes an
        # active lease, and the ordinary late decision starts from actual q.
        if (eta is not None and np.max(abs(q[:5]-reference[:5]))<.095
                and self.best is None):
            k=self.eyeclock.opportunities-1
            feature=cue(x,q,reference,eta)
            name='stock'; value=0.;p0=1.
            if self.selected is None or self.selected==k:
                if self.mode in ACT:name=self.mode
                else:
                    name,value,p0=self.val.choice(feature)
                    if self.mode=='random' and name!='stock':
                        name=str(self.coin.choice(self.val.allowed))
            item=dict(tick=tick,opportunity=k,cue=feature.tolist(),option=name,
                      advantage=value,baseline=p0,reference=reference.tolist(),moves=[])
            self.proposed.append(item)
            if name!='stock':self.pulse=item
        if self.pulse is None:return desired
        entry=self.pulse
        age=tick-entry['tick']
        if (age>=LEASE_TICKS or self.best is not None or (x is not None and x[4]<-.88)
                or stamp is None or tick*DT-stamp>.080):
            entry['end']=tick
            self.pulse=None
            return desired
        stride,lo,hi=self.limits
        ref0=np.asarray(entry['reference'])
        option=ACT[entry['option']]
        take=option!=0.
        dest=desired.copy()
        if age<PULSE_TICKS:
            dest[take]=np.clip(reference[take]+stride[take]*option[take],
                               np.maximum(lo[take],ref0[take]-MAX_REF),np.minimum(hi[take],ref0[take]+MAX_REF))
        else:
            dest[take]=reference[take]
        entry['moves'].append(tick)
        return dest


def restore(actor,train=None,proof=None,previous=0):
    source=_read(CARRY)
    with np.load(CARRY_NPZ) as f:
        serial=int(f['serial'])
    receipt=dict(source,rows=[None]*(serial-len(source['rows']))+source['rows'])
    course.resume(actor,CARRY_NPZ,receipt)
    if train is not None:
        course.resume(actor,train,dict(checkpoint_sha256=proof,rows=[None]*(actor.serial+previous)))


def received(r,who,arm):
    marks=[m for m in r['pulse'] if m['opportunity']==who]
    if not marks:return None,None
    mark=marks[0]
    hits=r['placements']['delivered']
    z=next((v for v in hits if v.get('near_bounce') and v['far_contact']['time']>=mark['tick']*DT-.035),None)
    if z is None:return mark,None
    if not z['near_landed'] and not any(e['kind']=='point' for e in r['events']):
        # A capped sample can stop at the next near bounce. It did not miss
        # this opportunity if the arm never got to attempt it.
        return mark,None
    return mark,z


def reward_row(case):
    stock=case['arms']['stock']
    m,s=received(stock,case['opportunity'],'stock')
    if m is None or s is None:return None
    if m['tick']*DT>=s['far_contact']['time']-1.e-9:return None
    h=None if not s.get('receive_line') else float(projected_height(s['receive_line']))
    gains={};actual={}
    for k in ('elbow','wrist'):
        mark,r=received(case['arms'][k],case['opportunity'],k)
        if (mark is None or r is None or mark['tick']!=m['tick'] or not mark['moves']
                or not all(same_trace(s[x],r[x]) for x in ('far_contact','near_bounce'))):
            continue
        before=m['tick']
        if stock['actions'][:before]!=case['arms'][k]['actions'][:before]:
            raise ValueError('A matched pulse changed its shared physical prefix')
        gains[k]=int(r['near_landed'])-int(s['near_landed'])
        answers=case['arms'][k]['placements']['delivered']
        after=next((x for x in answers if x['leg']==r['leg']+1),None)
        actual[k]=dict(legal=bool(r['near_landed']),answered=bool(r['near_landed'] and after and after['near_bounce']),
                       matched=True,actions=len(mark['moves']))
    return None if not gains else dict(id=case['id'],cue=m['cue'],stock=int(s['near_landed']),height=h,gain=gains,actual=actual,
                                      lead_ms=1000.*(s['far_contact']['time']-m['tick']*DT))


def qualified(rows):
    chosen=[]
    for which in ('elbow','wrist'):
        gains=[(r['id'],r['gain'][which],r['height']) for r in rows if which in r['gain']]
        good={r['id'] for r in rows if r['gain'].get(which,0)>0 and r['actual'][which]['answered']}
        routine=any(g<0 and h is not None and h>=1.047 for _,g,h in gains)
        if len(good)>=2 and sum(g for _,g,_ in gains)>0 and not routine:chosen.append(which)
    return chosen


def next_steps(receipt):
    result=[]
    for m in receipt['pulse']:
        if m['option']=='stock' or not m['moves']:continue
        t=m['tick']*DT
        o=next((z for z in receipt['placements']['delivered'] if z['far_contact']['time']>=t-.035),None)
        if o is not None:
            result.append(dict(arm=m['option'],baseline=m['baseline'],cue=m['cue'],legal=int(o['near_landed'])))
    return result


def run(stage,maximum):
    p=plan()
    training=stage=='probe'
    output=PROBE if training else GAMES
    paired=[] if training else _read(PROBE)['paired']
    strong=[] if training else qualified(paired)
    if not training:
        original=_read(PROBE)
        if not original['complete'] or not strong:
            raise ValueError('No repeatable same-ball gain from the causal pulse, or routine coverage was lost')
        paired=[dict(b,gain={k:v for k,v in b['gain'].items() if k in strong}) for b in paired]
    seq=[(c,g['opportunity']) for g in p['training'] for c in g['draws']] if training else [(g,None) for g in p['games']]
    d=_read(output) if output.exists() else dict(protocol=_hash(PLAN),rows=[],paired=[],complete=False)
    if d['protocol']!=_hash(PLAN):raise ValueError('Changed full-point assignments')
    if training:
        d['paired']=[q for row in d['rows'] if (q:=reward_row(row)) is not None]
    shots=mpc.measured_launches(FEEDS)
    ready=np.asarray(_read(CARRY)['ready'])
    reserved={r['id'] for r,i in seq}
    with np.load(mpc.BANK) as f:raw=mpc.DeepField(f,'local')
    risk=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with enabled(),mpc.centered(ready):
        a=mpc.arena()
        cam,rig,stride,lo,hi=mpc.resources(a)
        try:
            for j,(c,target) in enumerate(seq[len(d['rows']):maximum],start=len(d['rows'])):
                answers={}
                for arm in tuple(ACT) if training else ('stock','adaptive','random'):
                    memory=[x for r in d['rows'] for x in r['arms'].get(arm,{}).get('option_credit',[])]
                    with patch.object(mpc,'Fragments',lambda b,e:Carried(b,e,practice=[course.PRACTICE],held=reserved)):
                        actor=Player(mpc.BANK,raw,variant='elastic',budget=28,coverage=risk,mode=arm,
                                     val=Values(paired,memory),limits=(stride,lo,hi),opportunity=target,
                                     rng=np.random.default_rng([131004,c['seed']]))
                    try:
                        checkpoint=None if training or not j else ROOT/f'{arm}-{j:02d}.npz'
                        proof=None if checkpoint is None else d['rows'][-1]['arms'][arm]['checkpoint']
                        restore(actor,checkpoint,proof,j)
                        start=actor.priors.digest()
                        r=mpc.play(a,cam,rig,stride,lo,hi,ready,c,shots[c['id']],raw,actor,course.OPTIC,
                                   'frozen' if training else 'live',2*target+3 if training else 240)
                        r['pulse']=actor.proposed
                        if training and start!=actor.priors.digest():raise ValueError('Changed frozen next-ball comparator')
                        for k,v in enumerate(r['placements']['requested']):
                            if v['draw']!='random' or list(draw(c,k,'random',None)[0])!=v['target']:
                                raise ValueError('Changed continuous opponent draws')
                        if not training:
                            r['option_credit']=next_steps(r) if arm!='stock' else []
                            checkpoint=ROOT/f'{arm}-{j+1:02d}.npz'
                            r['checkpoint']=course.save(actor,checkpoint)
                        answers[arm]=r
                    finally:actor.engine.twin.close()
                row=dict(id=c['id'],card=c,opportunity=target,arms=answers)
                d['rows'].append(row)
                b=reward_row(row) if training else None
                if b:d['paired'].append(b)
                d['complete']=len(d['rows'])==len(seq)
                _write(output,d)
                print('TT131',stage,j+1,c['id'],{k:r['score']['learner'] for k,r in answers.items()},
                      None if b is None else b['gain'],flush=True)
        finally:
            cam.renderer._gl_context.make_current()
            cam.close();a.close()


def report():
    out={}
    if PROBE.exists():
        d=_read(PROBE);u=[b for r in d['rows'] if (b:=reward_row(r)) is not None]
        out['probe']=dict(completed=d['complete'],assignments=len(d['rows']),matched=len(u),
            effects={k:[v['gain'][k] for v in u if k in v['gain']] for k in ('elbow','wrist')},qualified=qualified(u),
            candidates={k:sum(bool(m['moves']) for r in d['rows'] for m in r['arms'][k]['pulse']) for k in ('elbow','wrist')},
            stock_returns=sum(b['stock'] for b in u),paired=u)
    if GAMES.exists():
        d=_read(GAMES);parts={}
        for k in ('stock','adaptive','random'):
            seq=[e['arms'][k]['score']['learner'] for e in d['rows']]
            parts[k]=dict(total=sum(seq),med=float(np.median(seq)),best=max(seq),zeros=seq.count(0))
        scores=[[r['arms'][k]['score']['learner'] for k in ('stock','adaptive','random')] for r in d['rows']]
        matches={mode:dict(same=0,gained=0,lost=0) for mode in ('adaptive','random')}
        for r in d['rows']:
            a=r['arms']['stock']['placements']['delivered']
            for mode,z in matches.items():
                b=r['arms'][mode]['placements']['delivered']
                for sa,sb in zip(a,b):
                    if not all(sa[x] and sb[x] and same_trace(sa[x],sb[x]) for x in ('far_contact','near_bounce')):continue
                    z['same']+=1
                    z['gained']+=int(not sa['near_landed'] and sb['near_landed'])
                    z['lost']+=int(sa['near_landed'] and not sb['near_landed'])
        out['games']=dict(complete=d['complete'],arms=parts,scores=scores,matches=matches,
                          signs={k: [sum(row[j]>row[0] for row in scores),sum(row[j]<row[0] for row in scores)]
                                 for j,k in enumerate(('adaptive','random'),1)})
    _write(ROOT/'summary.json',out)
    print(out,flush=True)


def verify(stage):
    d=_read(PROBE if stage=='probe' else GAMES)
    if not d['complete']:raise ValueError('Require a complete executed course before formal CAD verification')
    if stage=='probe':
        cases=[r for r in d['rows'] if (rr:=reward_row(r)) is not None]
        # Qualify all changed outcomes plus two physical witnesses even if
        # there were no paid changes. No new policy decisions run here.
        first={}
        for r in cases:first.setdefault(r['id'],r['card']['seed'])
        basic=list(first.items())[:2]
        cases=[r for r in cases if (r['id'],r['card']['seed']) in basic or any(reward_row(r)['gain'].values())]
    else:
        cases=[r for r in d['rows'] if len({a['score']['learner'] for a in r['arms'].values()})>1]
    ready=np.asarray(_read(CARRY)['ready'])
    outputs=[]
    with enabled(),mpc.centered(ready):
        a=mpc.arena(width=64,height=48,detail='cad')
        guard=GripClearance(a.model,stock=True)
        try:
            for row in cases:
                c=row['card']
                for arm,r in row['arms'].items():
                    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                    seen=[]
                    bounce=[]
                    clocks=[]
                    event=a._event
                    def body():
                        return dict(time=float(a.data.time),q=a.joints.tolist(),
                                    dq=a.data.qvel[a._near_dofs].tolist(),
                                    ref=a.data.ctrl[a._arm_ids[1][2]].tolist())
                    def observe(kind,**kw):
                        o=event(kind,**kw)
                        if kind=='contact' and kw.get('side')==-1:
                            seen.append(body())
                        if kind=='legal_return' and kw.get('side')==-1:
                            bounce.append(body())
                        return o
                    guarded(a,guard)
                    at={q['tick'] for q in r['pulse']}|{q['end'] for q in r['pulse'] if 'end' in q}
                    with patch.object(a,'_event',observe):
                        for j,u in enumerate(r['actions']):
                            if j in at:clocks.append(dict(tick=j,**body()))
                            a.exchange(u,mpc.FAR_COMMAND)
                    if digest_json(a.events)!=digest_json(r['events']):
                        raise ValueError('Actuator-only CAD replay changed the native event tape')
                    check=a.clearance_result()
                    if check['samples']!=round(a.data.time/a.model.opt.timestep):
                        raise ValueError('CAD check skipped a solver step')
                    a.sample_clearance(False)
                    outputs.append(dict(id=c['id'],seed=c['seed'],arm=arm,clearance=check,far=seen,
                                        near_bounce=bounce,clock_body=clocks))
        finally:a.close()
    _write(VERIFY.with_name(f'{stage}-verification.json'),dict(protocol=_hash(PLAN),rows=outputs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan','timing','probe','games','report','verify-probe','verify-games'))
    p.add_argument('--limit',type=int,default=240)
    args=p.parse_args()
    if args.stage in ('plan','timing','report'):
        {'plan':plan,'timing':timing,'report':report}[args.stage]()
    elif args.stage.startswith('verify-'):verify(args.stage.split('-')[1])
    else:run(args.stage,args.limit)
