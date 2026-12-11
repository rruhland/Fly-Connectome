"""Use TT584 until the first official earned return, then its already-running TT553."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt584_population_course as T, tt584_population_audit as Q
from . import tt462_streak_witness as V
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt588_earn_once')
PLAN=ROOT/'protocol.json'
CHECK=ROOT/'exact-opening-preservation.json'
REPORT=ROOT/'results.json'
SEED=5882231
M=T.M;A=T.A;C=T.C
STAGES=('related','retention','fresh')
ROLES=('stock','earned')
_W=None


class PublicAward:
    """Published own legal award counts only after a real public far delivery."""
    def __init__(self,carried):
        self.released=carried>0
        self.offered=False
        self.settle_clock=None
        self.prior=self.released

    def hear(self,sides,clock):
        if self.released:return
        for side in sides:
            if side==-1:self.offered=True
            elif side==1 and self.offered:
                self.released=True
                self.settle_clock=clock
                return


class EarnOnce:
    def __init__(self,theta,basis,carried):
        self.field=M.Player(theta,basis)
        self.prize=PublicAward(carried)
        self.clocks=0
        self.base_only=0
        self.last_active=None
        self.windows=[]

    @property
    def changed(self):return self.field.changed
    @property
    def onsets(self):return self.field.onsets
    @property
    def fallback(self):return self.field.fallback
    @property
    def cpu(self):return self.field.cpu

    def command(self,x,q,ref,stride,lo,hi):
        clock=self.clocks
        self.clocks+=1
        if self.prize.released:
            self.base_only+=1
            return self.field.fixed.command(x,q,ref,stride,lo,hi)
        self.last_active=clock
        return self.field.command(x,q,ref,stride,lo,hi)

    def receive(self,public_legal_sides):
        self.prize.hear(public_legal_sides,self.clocks-1)

    def audit(self):
        if self.clocks!=self.field.fixed.t:
            raise ValueError('The incumbent observer did not run on every actual clock')
        return dict(self.field.audit(), switch_clock=self.prize.settle_clock,
            prior_award=self.prize.prior, last_active=self.last_active,
            ordinary_clocks=self.base_only, continuous_incumbent=self.field.fixed.t)


def original_control(r,role):
    return dict(tape=r[role]['tape'],sha256=r[role]['tape_sha256'])


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    parent=T.check()
    pc=_read(T.REPORT);edge=_read(T.FINAL)
    if not edge['admitted']or not pc['exam']or len(pc['exam']['fresh']['rows'])!=24:
        raise ValueError('Expect already frozen and physically assessed TT584 motor field')
    with patch.multiple(T.R,ROOT=ROOT,NEW={'fresh':24},SEED=SEED):
        decks,n=T.R.fresh_decks()
    original={c['id']for d in parent['decks'].values()for c in d['assessment']}
    original.update(i for d in parent['decks'].values()for i in d['continuation_ids'])
    original.update(q['id']for q in parent['exams']['retention'])
    d=decks['fresh']; ids={c['id']for c in d['assessment']}|set(d['continuation_ids'])
    if original&ids:raise ValueError('TT588 fresh release reuses TT584 lineage')
    other=ROOT.parent/'tt585_episodic_memory/protocol.json'
    assert other.exists()
    other_p=_read(other)
    other_cards=list(T.R.S.C.NEAR.source.G.fresh.records(other_p))
    other_ids={q.get('id',q.get('release'))for q in other_cards}
    def reserves(q):
        if isinstance(q,list):
            for x in q:reserves(x)
        if isinstance(q,dict):
            for k,x in q.items():
                if k in ('continuation_ids','reserve_ids','reserved_ids')and isinstance(x,list):
                    other_ids.update(i for i in x if isinstance(i,int))
                elif isinstance(x,(dict,list)):reserves(x)
    reserves(other_p)
    if original&ids or other_ids&ids:
        raise ValueError('TT588 fresh IDs overlap TT585 or TT584')
    trial={}
    for to,old in [('related','fresh'),('retention','retention')]:
        trial[to]=[dict(c,stocks=original_control(r,'stock'),full=original_control(r,'trained'))
                   for c,r in zip(parent['exams'][old],pc['exam'][old]['rows'],strict=True)]
    trial['fresh']=[dict(index=i,id=c['id'],width=c['exposure'],bank='fresh')for i,c in enumerate(d['assessment'])]
    files=[Path(__file__),Path(T.__file__),Path(M.__file__),T.PLAN,T.FINAL,T.REPORT,Q.EFFECT,M.BASIS,other]
    p=dict(schema='tt588-earned-once-global-continuous-feedback-v1',prior=trial,
      fresh=d,seed=SEED,checked_registry_inputs=n,excluded_tt585_measured_ids=len(other_ids),
      raw_expected_prior_rescues=_read(Q.EFFECT)['panels']['fresh']['overall']['open_rescues'],
      lesson='The exact TT584 trained continuous controller acts until the first near legal score after a real far legal reply within the streak. Initial near feed is unearned. Controller listens only to the public referee legal score increments, not contacts, body truth, width or an episode ID. The same TT553 optic/body observer has been processing all actual commands from launch, and takes over unchanged from the control following that published score. No weight training or new selector.',
      held='Replay the exact previous 24 and 12 old full streaks for prefix verification and matched retention. Freeze a disjoint independent 24 full real points under fixed automatic TT478 opponent and qualified ROI. All serve/reply draws shared between entrants. Keep count through wins and missing feeds. Exact archived controls are used only for old panels, not substituted for new independent controls. Record independent whole-streak uncertainty plus paired opening exactness.',
      pins={str(f):_hash(f)for f in files})
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):
        raise ValueError('Changed source or enrolled comparison')
    return p


def context(p,stage,c):
    if stage=='fresh':return p['fresh'],c['index']
    return T.context(T.check(),c)


def init(cores,n):
    global _W
    with n.get_lock():
        i=n.value
        n.value+=1
    os.sched_setaffinity(0,{cores[i]})
    A.S.C.worker([cores[i]])
    _W=(check(),M.MotorBasis(M.setup()),_read(T.FINAL)['theta'])


def point(card,shot,n,count,actor):
    arena=A.roster.H.live.S.M.WORLD[0][0]
    exchange=arena.exchange
    def relay(*args,**kwargs):
        r=exchange(*args,**kwargs)
        # No physics observation fields are forwarded. This is the same ordinary
        # public scoreboard feed used to count playable returns and match score.
        actor.receive([int(e['side'])for e in r[-1]['events']if e['kind']=='legal_return'])
        return r
    with patch.object(arena,'exchange',relay):
        y=C.episode(card,shot,n,count,actor)
    audit=actor.audit()
    if y['closing_count'] is not None and not count and bool(y['counted_times'])!=(audit['switch_clock']is not None):
        raise ValueError('Public award release disagrees with independent tally')
    if audit['switch_clock']is not None and audit['switch_clock']!=audit['last_active']:
        raise ValueError('Controller changed before, or used its residual after, public release')
    if count and audit['material']:
        raise ValueError('A previously earned streak re-activated the field')
    y['motor']=audit
    return y


def verify(z,d,k):
    if not z.get('native_censored'):
        return A.S.match.verify_stream(z,d,k)
    q=z['points'][-1];old=z['points'][:-1];count=old[-1]['closing_count']if old else 0
    A.S.match.verify_stream(dict(complete=False,points=old,returns=count),d,k)
    c,shot=A.S.match.serve(d,k,len(old))
    s=V.native_stats(q['events'],truncated=True);r=V.update_count(count,s)
    if c!=q['card']or shot!=q['shot']or not r['unresolved']or q['counted_times']!=s['near_score_times']or z['returns']!=r['peak']:
        raise ValueError('Native censored lower bound is unproven')
    return z['returns']


def run(job):
    p,b,theta=_W
    stage,i,c,role=job; d,k=context(p,stage,c)
    if role=='stock' and stage!='fresh':
        f=Path(c['stocks']['tape']);z=_read(f)
        h=c['stocks']['sha256']
        if _hash(f)!=h:raise ValueError('Archived exact control changed')
        return i,role,dict(T.summarize(z),tape=str(f),sha256=h,id=c['id'],reused=True)
    f=ROOT/f'{stage}-{i:02d}-{role}.json.gz'
    key=dict(protocol=_hash(PLAN),stage=stage,index=i,role=role,id=c['id'])
    z=_read(f)if f.exists()else dict(**key,points=[],returns=0,complete=False)
    if any(z[k0]!=v for k0,v in key.items()):raise ValueError('Resume attempted a different candidate')
    verify(z,d,k)
    while not(z['complete']or z.get('native_censored')):
        n=len(z['points']);card,shot=A.S.match.serve(d,k,n)
        if role=='earned':
            q=point(card,shot,n,z['returns'],EarnOnce(theta,b,z['returns']))
        else:
            act=M.Player(np.zeros(M.DIM),b)
            q=C.episode(card,shot,n,z['returns'],act)
            q['motor']=act.audit()
        z['points'].append(q);z['complete']=q['reason']=='arm_fault'
        if q['reason']=='timeout':
            z['native_censored']=True;z['returns']+=len(q['counted_times'])
        else:
            z['returns']=q['closing_count']
        verify(z,d,k);_write(f,z)
    return i,role,dict(T.summarize(z),tape=str(f),sha256=_hash(f),id=c['id'])


def collect(executor,p,stage):
    cases=p['prior'][stage];rows=[dict()for _ in cases]
    items=[]
    for i,c in enumerate(cases):
        for r in ROLES[i%2:]+ROLES[:i%2]:
            items.append(executor.submit(run,(stage,i,c,r)))
    for f in as_completed(items):
        i,r,z=f.result();rows[i][r]=z
        print(f'TT588 {stage}/{i:02d} {r:6} {z["id"]} {z["score"]} open={z["opening"]} '
              f'material={z["material"]} cpu={z["cpu"]:.2f}',flush=True)
    return rows


def validate_pasts(p,rows):
    result=[]
    for c,r in zip(p['prior']['related'],rows,strict=True):
        f=Path(c['full']['tape']);old=_read(f);new=_read(Path(r['earned']['tape']))
        if _hash(f)!=c['full']['sha256']:raise ValueError('Earlier candidate changed')
        x,y=Q.one(old),Q.one(new)
        if not x or not y or x['incoming']!=y['incoming']or not x['legal']or not y['legal']:
            raise ValueError('Earlier candidate full run did not keep literal first delivery and award')
        trace=[]
        for a,b in zip(old['points'],new['points']):
            cut=b['motor']['switch_clock']
            n=cut+1 if cut is not None else len(b['actions'])
            if (a['card']!=b['card']or a['shot']!=b['shot']or a['actions'][:n]!=b['actions'][:n]):
                raise ValueError('Issued prefix differs before old field should have released')
            trace.append(dict(clocks=n,switch=cut,follow=b['motor']['ordinary_clocks'],
                              actual_clock_count=b['motor']['continuous_incumbent']))
            if cut is not None:break
        if not trace or trace[-1]['switch']is None:
            raise ValueError('Did not witness switch at an official earned return')
        result.append(dict(id=c['id'],old=x,new=y,applicable_prefix=trace))
    expected=p['raw_expected_prior_rescues']
    if {z['id']for z in result if z['id'] in expected and z['new']['legal']and z['new']['powered']}!=set(expected):
        raise ValueError('Did not reproduce all three previously answered opening rescues')
    x=dict(protocol=_hash(PLAN),identical_prior_prefixes=len(result),rescues_preserved=expected,rows=result)
    _write(CHECK,x)
    return x


def stats(p,stage,rows):
    cases=p['prior'][stage]
    paths=[[Path(r[k]['tape'])for k in ROLES]for r in rows]
    group=[dict(id=c['id'],width=c['width'],source=[str(f)for f in fs],
                first=[Q.one(_read(f))for f in fs],scores=[r[k]['score']for k in ROLES],
                changed=Q.difference(*map(_read,fs)))for c,fs,r in zip(cases,paths,rows,strict=True)]
    direct=T.panel(cases,[dict(stock=r['stock'],trained=r['earned'])for r in rows],('stock','trained'))
    rates=np.asarray([[z is not None and z['legal']for z in g['first']]for g in group],float)
    sums=np.asarray([g['scores']for g in group],float)
    rng=np.random.default_rng([SEED,STAGES.index(stage)])
    idx=np.concatenate([rng.choice([i for i,c in enumerate(cases)if c['width']==w],
                    size=(20000,sum(c['width']==w for c in cases)))for w in T.WIDTHS],axis=1)
    boot=sums[idx];bootp=rates[idx]
    ci=lambda y:np.quantile(y,[.025,.975]).tolist()
    # Wilson gives uncertainty even on 24/24 opening success, unlike the
    # percentile bootstrap on a unanimous observed marginal sample.
    n=len(group)
    def wilson(k):
        ph=k/n;z=1.95996398;d=1.+z*z/n
        mid=(ph+z*z/(2*n))/d;half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/d
        return [float(max(0.,mid-half)),float(min(1.,mid+half))]
    exact=[z for z in group if all(z['first']) and z['first'][0]['incoming']==z['first'][1]['incoming']]
    losses=[z['id']for z in exact if z['first'][0]['legal']and not z['first'][1]['legal']]
    gains=[z['id']for z in exact if not z['first'][0]['legal']and z['first'][1]['legal']]
    direct.update(opening=dict(exact=len(exact),lost=losses,gained=gains,
                old_fraction_wilson95=wilson(int(rates[:,0].sum())),new_fraction_wilson95=wilson(int(rates[:,1].sum()))),
           paired95=dict(description='Percentile across 20,000 matched width-stratified whole-streak bootstrap samples',
            median=ci(np.median(boot[:,:,1],axis=1)-np.median(boot[:,:,0],axis=1)),
            score_mean=ci(np.mean(boot[:,:,1]-boot[:,:,0],axis=1)),
            opening_fraction=ci(np.mean(bootp[:,:,1]-bootp[:,:,0],axis=1))),matched=group)
    if stage!='fresh':
        full=[T.summarize(_read(Path(c['full']['tape'])))for c in cases]
        direct['other_trial_same_roster_full_TT584']=dict(scores=[q['score']for q in full],
             paid=sum(q['opening']is True for q in full),median=float(np.median([q['score']for q in full])),
             total=sum(q['score']for q in full))
    return direct


def start(cores):
    p=seal();t=perf_counter();ctx=mp.get_context('spawn')
    with (ROOT/'run.lock').open('w')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=len(cores),mp_context=ctx,
                initializer=init,initargs=(cores,ctx.Value('i',0)))as executor:
            old=collect(executor,p,'related')
            q=validate_pasts(p,old)
            print('TT588 exact opening and continuous-observer proof',q['identical_prior_prefixes'],q['rescues_preserved'],flush=True)
            rows=dict(related=old)
            for stage in ('retention','fresh'):rows[stage]=collect(executor,p,stage)
    result=dict(protocol=_hash(PLAN),opening_validation=_hash(CHECK),wall_s=perf_counter()-t,
                panels={k:stats(p,k,v)for k,v in rows.items()})
    _write(REPORT,result)
    print('TT588 complete', {k:v['overall']for k,v in result['panels'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('phase',choices=('seal','run'))
    p.add_argument('--cores',nargs='+',type=int,default=[0,2,3,4]);a=p.parse_args()
    if a.phase=='seal':
        x=seal();print('TT588 sealed',_hash(PLAN),[c['id']for c in x['fresh']['assessment']],flush=True)
    else:start(a.cores)
