"""A real carried reward course for three direct, bounded physical return choices."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt516_tilt_trials as old,tt522_velocity_tempo as tempo
from . import tt462_streak_match as match,tt462_streak_witness as native
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt526_online_return');PLAN=ROOT/'protocol.json'
C=old.C;M=old.M;MP=old.MP
SEED=526981;N={'practice':16,'held':12};RESIDUE=15
ARMS=('stock','tilt+.04','brake-.22')
# Common deliberately weak action priors; chosen outcomes, not TT516's selected failures, update these.
MU=np.array([.83,.74,.74]);MASS=np.array([5.,4.,4.])
EXPLORE=.32

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=x for f,x in p['pins'].items()):raise ValueError('Changed direct controller or native law')
        return p
    pool,raw=match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    g=C.NEAR.source.G;files=set(g.manifests(before=526))
    for d in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if d==ROOT:continue
        for pat in ('**/protocol.json','*plan.json','*allocation*.json','**/streak-*.json.gz','**/new-*-original.json.gz'):
            files.update(d.glob(pat))
    for f in sorted(files):
        q=_read(f)
        for p in g.fresh.records(q):
            i=p.get('id',p.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(p[z] for z in ('seed','reply_seed') if isinstance(p.get(z),int))
        r=q.get('continuation_ids',[]) if isinstance(q,dict) else []
        if isinstance(r,list) and len(r)<=256:deny.update(x for x in r if isinstance(x,int))
    fp=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    seen={fp(i) for i in deny if i in raw};rng=np.random.default_rng(SEED);ids=[]
    for i in rng.permutation(sorted(j for j in pool.eligible(raw,deny,limits) if j%16==RESIDUE)):
        i=int(i);x=fp(i)
        if x not in seen:seen.add(x);ids.append(i)
    if len(ids)<68:raise ValueError(f'Only {len(ids)} independent natural recordings')
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    decks={}
    for n,(st,total) in enumerate(N.items()):
        take=ids[:total];ids=ids[total:];future=ids[:20];ids=ids[20:]
        H=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
                 exposure=('compact','lateral')[j%2],reply_seed=seed()) for j,i in enumerate(take)]
        decks[st]=dict(assessment=H,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in H},
            continuation_ids=future,seed=SEED+n+300000,physical_fingerprints={str(i):fp(i)for i in [*take,*future]})
    paths=(Path(__file__),Path(tempo.__file__),Path(old.tilt.__file__),Path(old.__file__),C.servo.phase.PLAN,
        C.servo.phase.WEIGHTS,C.NEAR.source.PLAN,Path(C.NEAR.local.partner.__file__),Path(C.speed.__file__),
        C.plan.PLAN,Path('artifacts/tt521_shadow_reference/natural-transfer/protocol.json'))
    p=dict(schema='tt526-true-online-three-direct-actions',roles=['carried','reset','stock'],decks=decks,
        pins={str(x):_hash(x) for x in paths},seed=SEED,residue=RESIDUE,
        arm_names=ARMS,common_prior_means=MU.tolist(),common_prior_masses=MASS.tolist(),forced_exploration=EXPLORE,
        compact_lateral_context='Bucket signed projected camera x+.12*vx into left, middle, right using ±.16m. At most 3 effective other-bucket outcomes contribute as back-off. No classifying short/long from early labels.',
        decision='On a chance-.32 designated independent receipt ticket actively try one of two alternate doses with equal probability, shared by stream, point and public opportunity ordinal across roles. Otherwise nonzero requires at least 3 actual rewards (global count), posterior mean improvement >.035 vs stock, and same local camera cue. Stock has zero exploration.',
        update='Both learner roles start equal and update as soon as official own success or a true played near fault settles, using only the chosen action and real binary return credit. Never reward a feed failure or unresolved attempt. Reset clears learned counts before each independent practice streak, not within streak. Carried retains and reads past streaks. Assessment freezes end carried and reset initial, exploration off. Reset assessment is analytically stock (no action reaches count threshold) and uses the same actual benchmark tapes.',
        complete='All normal scored points and TT462 win carry, unchanged TT478 native opponent. A timeout is unresolved, never a complete streak.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p)
    return p

def context(x):
    a=x[0]+.12*x[3]
    return 0 if a<-.16 else 2 if a>.16 else 1

class Memory:
    def __init__(self,table=None):
        self.table=np.zeros((3,len(ARMS),2),dtype=int) if table is None else np.asarray(table,int).copy()
    def values(self,k):
        local=self.table[k];other=self.table.sum(axis=0)-local;n=other.sum(axis=1)
        f=np.minimum(1.,3./np.maximum(1,n));b=local+f[:,None]*other
        return (MU*MASS+b[:,1])/(MASS+b.sum(axis=1))
    def choice(self,k,ticket):
        values=self.values(k);uses=self.table.sum(axis=(0,2))
        ready=[i for i in range(1,len(ARMS)) if uses[i]>=3 and values[i]>values[0]+.035]
        best=max(ready,key=lambda i:values[i],default=0)
        j=best if ticket==0 else ticket
        return j,dict(estimated_values=values.tolist(),behavior='explore' if ticket else 'greedy',
            best_supported=best,counts=uses.tolist(),local_counts=self.table[k].tolist(),ticket=ticket)
    def reward(self,key,arm,legal):
        self.table[key,arm,int(legal)]+=1

def phase_on_this_clock(prior,x):
    age=prior.age+1 if 0<=prior.age<4 else -1
    if x is not None:
        if x[4]>.9:age=-1
        if x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77 and prior.tick>=prior.next:age=0
    return age

def ticket(stream,p,ordinal):
    r=np.random.default_rng([SEED,stream,p,ordinal])
    return int(r.integers(1,len(ARMS))) if r.random()<EXPLORE else 0

class Live:
    def __init__(self,memory,role,stage,stream,ordinal,pose):
        self.memory=memory;self.role=role;self.train=stage=='practice' and role!='stock'
        self.stream=stream;self.ordinal=ordinal
        self.direct=old.tilt.Player();self.pace=tempo.Pace(self.direct,pose,1)
        self.entered={};self.far=0;self.paid=0;self.active=None

    def stop(self):
        self.direct.enabled=False;self.pace.enabled=False;self.active=None

    def step(self,t,x,q,ref,stride,lo,hi):
        no=max(self.far,self.paid+1)
        if no not in self.entered and phase_on_this_clock(self.direct.prior,x)>0 and C.admitted(x):
            key=context(x)
            proposal=ticket(self.stream,self.ordinal,no) if self.train else 0
            if self.role=='stock':arm=0;diag=dict(behavior='unchanged_stock',ticket=0)
            else:arm,diag=self.memory.choice(key,proposal)
            self.stop()
            self.direct.moves.clear();self.pace.moves.clear();self.pace.rate=None
            if arm==1:self.direct.configure('tilt',.04)
            elif arm==2:self.pace.configure('tilt',-.22)
            self.active=no
            self.entered[no]=dict(receipt=no,context=key,arm=arm,chosen_t=t,
                optical=x.tolist(),encoder=q.tolist(),reference=ref.tolist(),decision=diag,
                settled=None,legal=None,first_changed=None,delta_peak=0.,changed_controls=0,signed_actuation=[])
        u=self.pace.command(x,q,ref,stride,lo,hi)
        if self.active is not None:
            r=self.entered[self.active]
            d=self.direct.moves if r['arm']==1 else self.pace.moves if r['arm']==2 else ()
            if d and d[-1]['t']==t:
                v=d[-1]['actually_issued_delta'];mag=float(np.max(np.abs(v)))
                if mag>1.e-12:
                    r['signed_actuation'].append(dict(t=t,delta=v))
                    if r['first_changed'] is None:r['first_changed']=t
                r['delta_peak']=max(r['delta_peak'],mag);r['changed_controls']+=int(mag>=.025)
        return u

    def credit(self,i,legal,t):
        d=self.entered.get(i)
        if d is None:return
        if d['settled'] is not None:raise ValueError('Duplicate public attempt settlement')
        if t<d['chosen_t']:raise ValueError('Forward-looking reward')
        d['settled']=t;d['legal']=bool(legal);d['updated']=self.train
        if self.train:self.memory.reward(d['context'],d['arm'],legal)

    def referee(self,label,side,clock):
        if label=='legal_return':
            if side==-1:self.far+=1
            elif self.far>0:
                self.credit(self.far,True,clock)
                self.paid=self.far;self.stop()
        elif label=='point' and self.far>self.paid:
            self.credit(self.far,False,clock);self.stop()

    def audit(self,events,placements):
        public=rally_outcomes(events);delivered=placements['delivered']
        if len(public)!=self.far or len(delivered)!=self.far:raise ValueError('Public receive attribution mismatch')
        A=[]
        for i,r in self.entered.items():
            earned=public[i-1] if 0<i<=len(public) else None
            legal=None if earned is None or earned['reward'] is None else earned['legal']
            if r['legal']!=legal:
                raise ValueError(f"Causal reward mismatch {i}: {r['legal']} vs {legal}")
            r.update(received=earned is not None,credited=legal is not None,
                powered=bool(earned and earned['powered']),win_on_return=bool(earned and earned['won_on_return']))
            if earned is not None:
                d=delivered[i-1]
                r['postgame_contact']=bool(d['near_contact'])
                r['postgame_incoming']=old.origin.arrival(events,d) if d['near_bounce'] else None
            A.append(r)
        return A

def point(c,shot,role,stage,stream,p,opening_count,memory):
    a,res=M.WORLD[0];cam,rig,stride,lo,hi=res
    a.launch(shot,card=c);a.partner.reset(seed=c['seed'])
    optic=MP.Vision(rig,a.control_dt,raw=True);optic.eye=MP.LearnedOptics(optic.eye,C.NEAR.source.G.COURSE.OPTIC)
    ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    motor=Live(memory,role,stage,stream,p,a.joints);e0=memory.table.tolist()
    commands=[];ts=process_time()
    with patch.object(M.C.core,'draw',M.draw),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(optic,t,cam.capture() if t%2==0 else None,q)
            u=motor.step(t,x,q,ref,stride,lo,hi);commands.append(u.tolist());seen=len(a.events)
            _,_,end,cap,_=a.exchange(u,MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi)
            for e in a.events[seen:]:
                motor.referee(e['kind'],e.get('side'),t)
            if end or cap:break
    counter=match.PointCounter(opening_count);counter.observe(a.events);score=counter.finish()
    stats=native.update_count(opening_count,native.native_stats(a.events))
    if score['closing_count']!=stats['closing'] or score['reason']!=stats['reason']:
        raise ValueError('Independent native official credit tally disagreement')
    placements=a.point_placements()
    if any(list(M.draw(c,v['leg']))!=v['target'] for v in placements['requested']):
        raise ValueError('Opponent request distribution changed')
    records=motor.audit(a.events,placements)
    return C.servo.util.normalize(dict(**score,point_index=p,card=c,shot=shot,
        actions=commands,events=a.events,placements=placements,choices=records,
        stats_in=e0,stats_out=memory.table.tolist(),seconds_cpu=process_time()-ts))

def role_file(stage,role):return ROOT/f"{stage}-{role}.json.gz"

def campaign(role,core):
    p=seal();C.worker([core])
    if role not in p['roles']:raise ValueError('Wrong native role')
    learner=Memory()
    for stage,deck in p['decks'].items():
        if stage=='held' and role=='reset':continue
        path=role_file(stage,role)
        d=_read(path) if path.exists() else dict(protocol=_hash(PLAN),role=role,stage=stage,rows=[])
        if d['protocol']!=_hash(PLAN):raise ValueError('Changed role assignment')
        for j,x in enumerate(d['rows']):
            if x['complete']:match.verify_stream(x,deck,j)
        if stage=='practice' and role=='carried' and d['rows']:
            learner=Memory(d['rows'][-1]['stats_out'])
        for sj in range(len(d['rows'])-(bool(d['rows']) and not d['rows'][-1]['complete']),len(deck['assessment'])):
            if sj==len(d['rows']):
                if role!='carried':learner=Memory()
                x=dict(id=deck['assessment'][sj]['id'],points=[],complete=False,returns=0)
                d['rows'].append(x)
            else:
                x=d['rows'][sj];learner=Memory(x['stats_out'])
            while not x['complete']:
                n=len(x['points']);card,s=match.serve(deck,sj,n)
                if x['points'] and x['points'][-1]['reason']=='timeout':raise ValueError('Archive retains unresolved physical point')
                v=point(card,s,role,stage,sj,n,x['returns'],learner)
                x['points'].append(v);x.update(returns=v['closing_count'],complete=v['reason']=='arm_fault',
                    stats_out=v['stats_out'])
                match.verify_stream(x,deck,sj);_write(path,d)
                if v['reason']=='timeout':raise RuntimeError('Real timeout was preserved without artificial score')
            n=sum(z['credited'] for t in x['points'] for z in t['choices'])
            print('TT526',stage,role,sj+1,x['id'],x['returns'],len(x['points']),n,learner.table.sum(),flush=True)
        if stage=='practice':
            _write(ROOT/f'checkpoint-{role}.json',dict(protocol=d['protocol'],experience_sha256=_hash(path),
                roles=role,assessment_table=learner.table.tolist() if role=='carried' else Memory().table.tolist()))

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','play'))
    cli.add_argument('--role',choices=('carried','reset','stock'),default='stock')
    cli.add_argument('--core',type=int,default=2);a=cli.parse_args()
    if a.stage=='seal':seal()
    else:campaign(a.role,a.core)
