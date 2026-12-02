"""Native stock learner on occasionally pooled TT350 high later opportunities."""
from argparse import ArgumentParser
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt340_middle_low_practice as old, tt350_pooled_high as high
from .tt19_view_full_game import digest_json
from .tt39_joint_credit import Credited
from .tt49_cumulative_memory import load_rows
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt352_high_learning')
PLAN=ROOT/'protocol.json'
GAME=old.GAME
OP=high.OP
BASE=high.ACTUAL_LATER
SOURCE=old.SOURCE
SEED=352021226
P=.55
N=6
DT=old.base.native.DT
CAP=GAME.CAP
ROLES={
    'live':('practice',True,'mixed',False), 'frozen':('practice',False,'mixed',False),
    'later-entry':('later',False,'matched',True), 'later-carried':('later',False,'matched',True),
    'ordinary-entry':('ordinary',False,'ordinary',False), 'ordinary-carried':('ordinary',False,'ordinary',False)}


def tape(k):return ROOT/(k+'.json.gz')
def path_for(k):return ROOT/(k+'-plan.json')
def bank(k):return ROOT/'source-banks'/(str(k)+'.json.gz')
def reference(k):return high.ROOT/('later-'+str(k)+'-pooled.json.gz')


def enabled(mode,c,leg):
    if leg==0:return False
    if mode=='matched':return leg==1
    if mode!='mixed':return False
    return np.random.default_rng([c['reply_seed'],leg,SEED,59]).random()<P


def portfolio(mode,c,leg,fallback=True):
    if not enabled(mode,c,leg):return high.ORIGINAL_PORTFOLIO(c,leg,fallback)
    if leg==1:return high.variants(c,leg,fallback)
    ordinary=high.ORIGINAL_PORTFOLIO(c,leg,fallback)
    rng=np.random.default_rng([c['reply_seed'],leg,high.SEED])
    goals=list(OP.atlas().route_goals('high_new',rng))
    return [dict(q,rank=j) for j,q in enumerate(goals+ordinary[3:])]


class HighTrace(GAME.active.Trace):
    def result(self,placements,events):
        out=super().result(placements,events)
        for r,o in zip(out,placements['delivered'],strict=True):
            path=high.later.timed_path(self,o,events)
            proofs=[w for w in r['all_independent_cells'] if w['state'][3]>=1.25 and w['cell'][1]>=25]
            h=o['near_contact']; xyz=h['ball'] if h else None
            r['tt352']=dict(proofs=proofs,actual_ball_at_contact=xyz,actual_high_contact=bool(xyz and xyz[2]>=1.25),
                            max_z_before_touch=float(np.max(path[:,3])) if len(path) else None,
                            separation_bounce_contact_sha256=arrival(events,o),
                            post_bounce_native=path.tolist() if o['leg']==1 else None)
        return out


@contextmanager
def opponent(mode):
    if mode=='ordinary':
        yield
        return
    class Partner(high.Partner):
        def reset(self,**kw):
            super().reset(**kw)
            self.high_log=[];self.attempts=[];self.study_leg=None
        def _plan(self,*a,**kw):
            leg=self.requests[-1]['leg'];self.study_leg=leg if enabled(mode,self.arena.card,leg) else None
            start=len(self.high_log)
            stroke,note=super()._plan(*a,**kw)
            if len(self.high_log)>start:
                for n in self.high_log[start:]:n['clock_s']=self.arena.data.time
            return stroke,note
    with (patch.object(OP,'portfolio',lambda c,leg,fallback=True:portfolio(mode,c,leg,fallback)),
          patch.object(OP,'CellPartner',Partner)):
        yield


def restore_banks(d):
    """Exact causal public score credit reconstitution, without replaying any native action."""
    state=Credited.__new__(Credited);state.online=deque(load_rows(SOURCE),maxlen=768)
    with np.load(GAME.weights(SOURCE)) as f:serial=int(f['serial'])
    receipts={}
    for c,r in zip(d['cards'],d['rows'],strict=True):
        i=c['id'];before=state.digest()
        if before!=r['memory']['before']:raise ValueError('Original authored course entering FIFO did not reconstruct')
        path=bank(i);path.parent.mkdir(parents=True,exist_ok=True)
        w=GAME.weights(path); st=SimpleNamespace(priors=state,serial=serial)
        sha=GAME.COURSE.save(st,w)
        stub=dict(cards=[],rows=[None]*(serial-1)+[dict(memory=dict(after=before))], checkpoint_sha256=sha,
                  tt352_prior=dict(id=i,serial=serial,preexisting_source_sha256=_hash(BASE),prior_digest=before))
        if path.exists() and _read(path)!=stub:raise ValueError('Existing reconstructed bank changed')
        if not path.exists():_write(path,stub)
        pub=_read(Path(r['tt340_public']['path'])); h=pub['controls']; serial+=1
        if [a[3] for a in h]!=r['actions']:raise ValueError('Original public controls changed')
        hist=[(t,None if x is None else np.asarray(x),np.asarray(q),np.asarray(ref),np.asarray(n[-1]))
              for (t,x,q,u,ref),n in zip(h[:-1],h[1:],strict=True)]
        learned=0;awards=[t for s,t in pub['official_legal_scores'] if s==1][1:]
        if len(awards)!=r['score']['learner']:raise ValueError('Wrong own public reward count')
        for score,t in enumerate(awards,1):
            n=int(np.ceil(t/DT-1e-8))
            if n>len(hist):raise ValueError('Credit would need an unstored last joint reference')
            learned+=state.keep(hist[max(0,n-150):n],('live',serial,score))
        if state.digest()!=r['memory']['after'] or learned!=r['planner']['credited_fragments']:
            raise ValueError('Exact original credit digest/amount does not agree')
        receipts[str(i)]=dict(bank=str(path),bank_sha256=_hash(path),weight_sha256=sha,entrance=before,
                             reproduced_original_exit=state.digest(),reproduced_original_fragments=learned)
    return receipts


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Pooled native law, exact input or policy changed')
        return p
    d=old.confirm('ordinary-live'); high_plan=_read(high.PLAN)
    if d['cards']!=high_plan['cards'] or any(_hash(Path(f))!=h for f,h in high_plan['inputs'].items()):
        raise ValueError('Not the independently commissioned TT350 law and assignments')
    rc=restore_banks(d); layouts={}; seeds=set(); deny=set()
    ref=old.base.low.pool; shots=ref.measured_launches(GAME.FEEDS)
    _,_,historical,deny0,bounds,_=ref.reference.candidate_pool();seeds.update(historical);deny.update(deny0)
    for f in GAME.manifests(before=352):
        for c in GAME.fresh.records(_read(f)):
            if c.get('id',c.get('release')) in shots:deny.add(c.get('id',c.get('release')))
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    deny.update(c['id'] for c in d['cards'])
    rng=np.random.default_rng(SEED)
    def seed():
        while (x:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(x);return x
    valid=sorted(ref.eligible(shots,deny,bounds),key=lambda i:ref.rotate(shots[i])['pos_x'])
    groups=list(np.array_split(valid,3))
    for scope in ('practice','later','ordinary'):
        ids=[]
        for j in range(3):
            picks=rng.choice(groups[j],N//3,replace=False); groups[j]=np.setdiff1d(groups[j],picks);ids+=list(map(int,picks))
        rng.shuffle(ids)
        cards=[dict(ref.card(i,'full',j,seed()),profile='reach',opening='random',reply_seed=seed()) for j,i in enumerate(ids)]
        layouts[scope]=dict(assessment=cards,shots={str(i):ref.rotate(shots[i]) for i in ids},cap=5 if scope=='later' else CAP)
    layouts['practice'].update(practice=layouts['practice']['assessment'],min_practice_starts=N,dose=10**8)
    match=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        f=reference(c['id']); wake=_read(f)
        if not wake['eligible'] or wake['protocol']!=_hash(high.PLAN):raise ValueError('Missing original independent physical reference')
        match.append(dict(id=c['id'],card=c,shot=r['shot'],reference=str(f),reference_sha256=_hash(f),source=rc[str(c['id'])]))
    pins=[high.PLAN,Path(high.__file__),Path(high.narrow.__file__),BASE,GAME.weights(BASE),SOURCE,GAME.weights(SOURCE),
          Path(OP.__file__),OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES,Path(old.base.native.driver.__file__),GAME.FEEDS,GAME.COURSE.OPTIC,
          *(Path(v['tt340_public']['path']) for v in d['rows']),*(reference(c['id']) for c in d['cards'])]
    p=dict(schema='tt352-native-high-receives-v1',seed=SEED,pins={str(f):_hash(f) for f in pins},rounds=N,
           probability=P,match=match,layouts=layouts,excluded_ids=sorted(deny),
           protocol='Matched assay re-earns each of all eight original TT350 first own scores with original public controller and '
                    'digest-reconstructed prepoint bank, never recorded commands or targets. Forced first later TT350 invitation '
                    'then ordinary full point; frozen and same-source within-point live variants are not longitudinal evidence. '
                    'Free six-start live and frozen full-point roles both start TT296, choose independent .55 TT350 invitations '
                    'on each later leg and keep ordinary on openings and fallback. Assess attained live bank on six independent '
                    'later challenge starts with shared original stock entrance until first real own paid, then unchanged frozen '
                    'prior replacement; all six separate ordinary assignments play unconditioned full points. No outcome-based exclusion.')
    _write(PLAN,p)
    for s,d in layouts.items():_write(path_for(s),dict(d,protocol_sha256=_hash(PLAN)))
    for m in match:_write(path_for('matched-'+str(m['id'])),dict(assessment=[m['card']],practice=[m['card']],shots={str(m['id']):m['shot']},
           cap=CAP,min_practice_starts=1,dose=10**8,protocol_sha256=_hash(PLAN)))
    print('sealed TT352',[(k,[q['id'] for q in v['assessment']]) for k,v in layouts.items()],flush=True)
    return p


def finished(target,expect):
    d=_read(target)
    if len(d['rows'])!=expect or len(d['cards'])!=expect or d['checkpoint_sha256']!=_hash(GAME.weights(target)):
        raise ValueError('Incomplete native course or torn checkpoint')
    return d


def run(role):
    p=seal(); split=role.split('-'); match=None
    if split[0]=='matched':
        ident=int(split[-1]);match=next(m for m in p['match'] if m['id']==ident); scope='matched-'+str(ident)
        live=split[1]=='live'; mode='matched'; switch=False; source=bank(ident)
        if (_hash(source)!=match['source']['bank_sha256'] or _hash(GAME.weights(source))!=match['source']['weight_sha256']):
            raise ValueError('Original matched entrance bank changed')
    else:
        scope,live,mode,switch=ROLES[role];source=tape('live') if role=='ordinary-carried' else SOURCE
    s=path_for(scope); deck=_read(s); orig=GAME.MP.play; f=tape(role)
    alt=None
    if role=='later-carried':
        data=finished(tape('live'),N); alt=(load_rows(tape('live')),data['rows'][-1]['memory']['after'])
    def records(feed):
        if Path(feed)!=GAME.FEEDS:raise ValueError('Wrong sealed measured releases')
        return {int(k):v for k,v in deck['shots'].items()}
    def play(*a,**kw):
        arena,card,pl=a[0],a[7],a[10];step,exchange=pl.step,arena.exchange
        when=None; tick=0
        if alt:
            prior=copy(pl.priors);prior.online=deque(alt[0],maxlen=768)
            if hasattr(prior,'stamp'):prior.stamp=None
            if prior.digest()!=alt[1]:raise ValueError('Frozen acquired bank failed verification')
        def decide(*b,**k):
            if alt and when is not None:
                with patch.object(pl,'priors',prior):return step(*b,**k)
            return step(*b,**k)
        def actual(*b,**k):
            nonlocal when,tick
            out=exchange(*b,**k);tick+=1
            if when is None and any(e['kind']=='legal_return' and e['side']==1 for e in out[-1]['events']):
                if old.base.native.audit(arena.events,opening_side=1)['learner']==1:when=tick
            return out
        with patch.object(arena,'exchange',actual),patch.object(pl,'step',decide):r=orig(*a,**kw)
        if alt and prior.digest()!=alt[1]:raise ValueError('Assessment wrote to acquired memory')
        if any(x['portfolio']!=portfolio(mode,card,x['leg']) for x in r['placements']['requested']):
            raise ValueError('Actual far opportunity does not use assigned protocol')
        r['tt352']=dict(role=role,first_own_score_control=when,switched_after_own_score=bool(alt and when),
           effective_later_digest=alt[1] if alt else r['memory']['before'],opponent_log=getattr(arena.partner,'high_log',[]),mode=mode)
        return r
    with (opponent(mode),patch.object(GAME,'checked',lambda:deck),patch.object(GAME,'CAP',deck['cap']),
          patch.object(GAME,'FORKS',()),patch.object(GAME.MP,'measured_launches',records),
          patch.object(GAME.MP,'play',play),patch.object(GAME.active,'Trace',HighTrace),old.base.native.driver.enabled()):
        GAME.evaluate(role=role,plan=s,path=f,source=source,draw_count=len(deck['assessment']),live=live)
    return finished(f,len(deck['assessment']))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('role');o=a.parse_args().role
    p=seal()
    if o=='matched-frozen' or o=='matched-live':
        for m in p['match']:run(o+'-'+str(m['id']))
    elif o!='seal':run(o)
