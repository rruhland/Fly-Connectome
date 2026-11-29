"""Fixed-memory, fixed-compute motor option coverage with a slot-matched blind control."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt152_single_game_transfer as previous
from . import tt153_memory_factorial as factor
from .tt111_course_report import validate, summarize, paired_delta
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card, opening_candidates
from .tt37_joint_report import replay_case
from .tt37_opponent import draw
from .tt54_training_speedups import enabled
from .tt80_course_report import matched_subset
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt163_reachable_retrieval')
PLAN=ROOT/'protocol.json'
GATE=ROOT/'screen.json.gz'
FRESH=ROOT/'fresh.json'
PROOF=ROOT/'native-proof.json'
ARCHIVE=previous.ROOT/'fresh-after.json.gz'
BANK=previous.POST
course, mpc=previous.banks.course, previous.banks.course.mpc
MODES=('stock','diverse','blind')
N=12
POOL=21
REPLACE=2


def signature(u):
    return sha256(np.ascontiguousarray(u,dtype='<f8').tobytes()).hexdigest()


def plans(feeds):
    d=_read(ARCHIVE)
    source=_read(previous.comparison.PLAN)
    ds=[(i,c,r) for i,(c,r) in enumerate(zip(d['cards'],d['rows'],strict=True))
        if r['searches'] and r['placements']['delivered'] and
           r['searches'][0]['tick']<r['placements']['delivered'][0]['near_bounce']['step']+24]
    # Preassigned from untreated outcomes only. Mixed opening miss/paid and no
    # favoring a trial result. Preserve archived order within these categories.
    cases=[]
    for paid,limit in ((False,3),(True,5)):
        group=[(i,c,r) for i,c,r in ds if bool(r['placements']['delivered'][0]['near_landed'])==paid]
        for i,c,r in group[:limit]:
            cases.append(dict(index=i,card=c,tick=r['searches'][0]['tick'],paid=paid))
    if len(cases)!=8 or len({c['card']['id'] for c in cases})!=len(cases):
        raise ValueError('Expected eight exact independent reached diagnostic offers')
    used={c['id'] for c in d['cards']}|{c['id'] for k in ('practice','assessment') for c in source[k]}
    used|=set(_read(previous.comparison.learner.trial.PLAN)['exclude'])
    used|={c['id'] for c in _read(previous.PLAN)['known']}
    used|={c['id'] for c in _read(BANK)['cards']}
    used|={z['card']['id'] for p in (mpc.BANK,course.PRACTICE) for z in _read(p.with_suffix('.json'))['practice']}
    launches=[s['id'] for s in opening_candidates(mpc.measured_launches(feeds)) if s['id'] not in used]
    rng=np.random.default_rng(163917)
    prospective=[dict(card(int(i),'full',j,int(rng.integers(1,2**30))),profile='reach',opening='random',
                      reply_seed=int(rng.integers(1,2**30))) for j,i in enumerate(rng.permutation(launches)[:N])]
    if len(prospective)!=N:
        raise ValueError('Not enough disjoint measured openings')
    files=(ARCHIVE,BANK,factor.weights(BANK),feeds,mpc.BANK,course.PRACTICE,
           previous.comparison.PLAN,previous.comparison.learner.trial.PLAN,
           previous.PLAN,course.OPTIC)
    p=dict(schema='tt163-reachable-retrieval-v1',cases=cases,practice=prospective,exclude=sorted(used),
           sources={str(f):_hash(f) for f in files},budget=28,root_slots=7,eligible_pool=POOL,replaced_at_most=REPLACE,
           policy='At the first ordinary replan of each new incoming offer only, retain field and warm incumbent and at least five of the seven ordinary roots, including the nearest two. Select at most two additional locally retrieved paid movements by complementary early physically issuable reference rates, using fixed covariance shrinkage learned from the exact same paid memory. Do not add, remove or reorder the bank, adopt a remembered command without its ordinary robust check, change the hard motor/CAD limits, or expose native truth or future reply.',
           sham='Same eligible pool, kept slots, changed slots, near-rank matching and compute budget. Use one independently seeded blind choice among local ranks per admitted changed slot. Never consume controller RNG to select extra roots. The same unchanged ordinary planner draws its noise through the common causal prefix.',
           gate='Frozen matched diagnostic: if diversity alone earns an actual exact-incoming legally returned/answered first stroke that both stock and blind miss, or gives at least two release-distinct differently commanded actual legal and answered first strokes with no first loss versus either control and on at least one there is a subsequent additional actual legal return over both, open all twelve fresh full-game assignments. Exact far hit and near bounce before first motion required. No advancement on more nominal plans, mismatched inputs, larger trial budget, or unissued proposals.',
           course='Complete all twelve fresh starts in all three arms only after gate. Frozen same memory and ordinary random TT37 exogenous draws, independently reactive after altered outgoing balls. Count all zeros. Paired own and opponent records, same-incoming results, wins/losses, median and reached five/fifteen. No lucky restart.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Changed preregistered design')
    if not PLAN.exists():_write(PLAN,p)
    return p


def issued(goals,reference,stride,low,high):
    ref=np.broadcast_to(reference,(len(goals),len(reference))).copy()
    u=[]
    for g in np.asarray(goals).transpose(1,0,2):
        rate=np.clip((np.clip(g,low,high)-ref)/stride,-.8,.8)
        u.append(rate[:,:5])
        ref=np.clip(ref+stride*rate,low,high)
    return np.asarray(u).transpose(1,0,2)


def features(rate):
    half=np.asarray(rate)
    return np.concatenate((half[:,:5].mean(axis=1),half[:,5:12].mean(axis=1),
                           half[:,12:].mean(axis=1)),axis=1)


class Cover:
    def __init__(self,actor,mode,limits):
        self.frozen=actor.priors
        self.ordinary=actor.priors.priors
        self.mode=mode
        self.limits=limits
        stride,lo,hi=limits
        all_rows=[*actor.priors.rows,*actor.priors.online]
        # Exact recorded paid-reference increments, learned before these offers.
        base=np.stack([z[1] for z in all_rows])
        d=np.clip(np.diff(base[:,:16,:5],axis=1)/stride[:5],-.8,.8)
        X=features(d)
        cov=np.cov(X.T)
        R=np.linalg.cholesky(.65*cov+.35*np.diag(np.diag(cov))+.065*np.eye(len(cov)))
        self.whiten=np.linalg.solve(R,np.eye(len(R))).T
        self.log=[]

    def select(self,x,q,ref,limit,tick):
        pool=self.ordinary(x,q,ref,max(limit,POOL))
        n=len(pool)
        if limit!=7 or n<=limit+1:return pool[:limit]
        goals=np.stack([z[0] for z in pool])
        commands=issued(goals,ref,*self.limits)
        W=features(commands)@self.whiten
        dis=np.linalg.norm(W[:,None]-W[None,:],axis=2)
        champions=list(range(limit))
        changes=[]
        for _ in range(REPLACE):
            alternatives=[]
            for s in (i for i in range(2,limit) if not any(p[0]==i for p in changes)):
                rest=[j for v,j in enumerate(champions) if v!=s]
                current=float(min(dis[champions[s],rest]))
                for j in range(limit,n):
                    if j in champions:continue
                    # Cost for context rank; mathematically bounded effect, no
                    # claim that farther cousins are useful from every body.
                    gain=float(min(dis[j,rest]))-current-.022*(j-limit)
                    first=float(np.max(np.linalg.norm(commands[j,:5]-commands[champions[s],:5],axis=1)))
                    if first>=.24:
                        alternatives.append((gain,-j,-s))
            if not alternatives:
                break
            gain,j,s=max(alternatives);j=-j;s=-s
            if gain<.56:break
            champions[s]=j
            changes.append((s,j))
        choice=list(champions)
        if self.mode=='blind' and changes:
            # Private label-blind draw with the same displacement slots and
            # comparable proximity ranks. Tactical planner RNG is unaffected.
            rng=np.random.default_rng(int(signature(np.r_[x,q[:5],ref[:5]])[:16],16)^int(tick))
            choice=list(range(limit));taken=set()
            for s,j in changes:
                near=[i for i in range(max(limit,j-3),min(n,j+4)) if i not in taken and i!=j]
                if not near:near=[i for i in range(limit,n) if i not in taken and i!=j]
                if not near:near=[i for i in range(limit,n) if i not in taken]
                v=int(rng.choice(near));choice[s]=v;taken.add(v)
        if self.mode=='stock':choice=list(range(limit))
        tri=np.triu_indices(limit,1)
        self.log.append(dict(tick=tick,wanted=champions,actual=choice,changed=len(changes),
             delta5=[float(np.max(np.linalg.norm(commands[j,:5]-commands[i,:5],axis=1))) for i,j in enumerate(choice) if i!=j],
             neighborhood=float(np.mean(dis[np.ix_(choice,choice)][tri])),
             nominal=float(np.mean(dis[:limit,:limit][tri])),
             hashes=[signature(goals[i]) for i in choice]))
        return [pool[i] for i in choice]


class Cut(Exception):
    pass


def phase(stage, feeds, p, dest, spec=None):
    ordinary=mpc.play
    if spec is None:
        use=p['practice']; expected=None
    else:
        use=[spec['card']]
        d=_read(ARCHIVE);expected=d['rows'][spec['index']]
    collected={}

    def wrapper(*pos,**kw):
        arena,actor=pos[0],pos[10]
        selector=Cover(actor,stage,pos[3:6])
        step0,search0,exchange0=actor.step,actor.search,arena.exchange
        next_offer=True
        t=-1
        actions=[]
        chosen_count=[]
        before,watch=actor.priors.digest(),None if spec is None else spec['tick']
        def step(tick,eye,x,q,r,b):
            nonlocal next_offer,t
            t=tick
            if x is not None and x[4]>.9:
                next_offer=True
            return step0(tick,eye,x,q,r,b)
        def search(tick,*xs):
            nonlocal next_offer
            if watch is not None:
                enabled=tick==watch
            else:
                enabled=next_offer
            next_offer=False
            if enabled:
                # Causal matched probes may alter candidates only, not the RNG
                # state at common first decision or count of candidate roots.
                state=digest_json(actor.rng.bit_generator.state)
                with patch.object(actor.priors,'priors',lambda x,q,r,l:selector.select(x,q,r,l,tick)):
                    out=search0(tick,*xs)
                note=actor.notes[-1] if actor.notes and actor.notes[-1]['tick']==tick else {}
                chosen_count.append(dict(tick=tick,rng=state,pick=note.get('chosen'),robust=note.get('robust')))
                return out
            return search0(tick,*xs)
        def exchange(u,far):
            if t<watch and not np.array_equal(np.asarray(u).view(np.uint64),np.asarray(expected['actions'][t]).view(np.uint64)):
                raise ValueError(f'Changed ordinary prefix command {t}')
            if t==watch:
                prefix=[e for e in expected['events'] if e['time']<=arena.data.time+1.e-8]
                if digest_json(prefix)!=digest_json(arena.events):
                    raise ValueError('Changed stock events before first root choice')
            outcome=exchange0(u,far)
            actions.append(np.asarray(u).tolist())
            if outcome[2] or outcome[3] or arena.rival_returns>=3:
                collected.update(actions=actions,score=audit(arena.events,opening_side=1),events=arena.events.copy(),
                    placements=arena.point_placements(),memo=before,motor=arena.motor_audit(),
                    planner=dict(actor.diag),watch=watch,select=selector.log,choose=chosen_count)
                raise Cut
            return outcome
        with patch.object(actor,'step',step),patch.object(actor,'search',search):
            if watch is not None:
                with patch.object(arena,'exchange',exchange):
                    return ordinary(*pos,**kw)
            result=ordinary(*pos,**kw)
            result['option_coverage']=selector.log;result['retrieval_decisions']=chosen_count
            return result
    with TemporaryDirectory(prefix='tt163-course-') as tmp:
        local=Path(tmp)/'plan.json'
        if spec is None:
            # Stable digest matters for resumed full courses. Use the actual
            # sealed plan in every mode and keep snapshots with each arm.
            local=PLAN
        else:
            _write(local,dict(practice=use))
        args=SimpleNamespace(deck='practice',mode='frozen',n=len(use),feeds=feeds,cap=240,resume=spec is None and dest.exists())
        with patch.object(mpc,'play',wrapper):
            try:previous.banks.evaluate(args,BANK,local,dest)
            except Cut:
                if spec is None:raise
    return collected


def qualified(old, other):
    a,b=(r['placements']['delivered'][0] for r in (old,other))
    if any(digest_json(a[k])!=digest_json(b[k]) for k in ('far_contact','near_bounce')):
        raise ValueError('Changed first actual incoming contact or bounce')
    paid=bool(b['near_landed'])
    answered=paid and len(other['placements']['delivered'])>1 and bool(other['placements']['delivered'][1]['near_bounce'])
    if a.get('near_contact') is not None and b.get('near_contact') is not None:
        p=np.asarray(a['near_contact']['location']);q=np.asarray(b['near_contact']['location'])
        separated=[]
        for r,o in ((old,a),(other,b)):
            e=next((e for e in r['events'] if e['kind']=='separation' and e.get('collider')=='learner_racket'
                    and e['time']>=o['near_contact']['time']),None)
            separated.append(None if e is None else np.asarray(e['velocity']))
        dd=float(np.linalg.norm(separated[0]-separated[1])) if all(x is not None for x in separated) else 0.
        different=bool(np.linalg.norm(p-q)>.008 or dd>.25)
    else:
        dd=0.;different=paid and not a['near_landed']
    return dict(paid=paid,answered=answered,different=different,outgoing_delta=dd)


def screen(feeds):
    p=plans(feeds)
    receipt=_read(GATE) if GATE.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.)
    if receipt['protocol']!=_hash(PLAN):raise ValueError('Changed matched comparison')
    cpu,past=process_time(),receipt['cpu_s']
    for spec in p['cases'][len(receipt['rows']):]:
        with TemporaryDirectory(prefix='tt163-screen-') as w:
            arms={k:phase(k,feeds,p,Path(w)/(k+'.json.gz'),spec) for k in MODES}
        a,b,c=(arms[k] for k in MODES)
        if any(not r or len(r['choose'])!=1 for r in arms.values()):
            raise ValueError('Missing branch at first ordinary replan')
        if len({r['choose'][0]['rng'] for r in arms.values()})!=1 or len({digest_json(r['memo']) for r in arms.values()})!=1:
            raise ValueError('Different same-state planner random seed or memory')
        diverse,blind=qualified(a,b),qualified(a,c)
        over_blind=qualified(c,b)
        receipt['rows'].append(dict(spec=spec,arms=arms,diverse=diverse,blind=blind,over_blind=over_blind))
        receipt.update(cpu_s=past+process_time()-cpu,complete=len(receipt['rows'])==len(p['cases']))
        _write(GATE,receipt)
        print(spec['card']['id'],'own',[r['score']['learner'] for r in arms.values()],
              'first',[bool(r['placements']['delivered'][0]['near_landed']) for r in arms.values()],
              'changed roots',[r['select'][0]['actual'] if r['select'] else [] for r in arms.values()],
              diverse,flush=True)
    rows=receipt['rows']
    n=sum(r['spec']['paid'] and not r['diverse']['paid'] or r['blind']['paid'] and not r['diverse']['paid'] for r in rows)
    rescue=sum((not r['spec']['paid']) and not r['blind']['paid'] and r['diverse']['answered'] for r in rows)
    changed=[r for r in rows if r['diverse']['answered'] and r['diverse']['different'] and r['over_blind']['different']]
    downstream=any(r['arms']['diverse']['score']['learner']>
                   max(r['arms'][k]['score']['learner'] for k in ('stock','blind')) for r in changed)
    receipt.update(advance=bool(rescue or (len(changed)>=2 and not n and downstream)),qualified_answered=len(changed),
                   differential_rescues=rescue,first_losses=n,extra_downstream=downstream)
    _write(GATE,receipt)
    print('open full trial',receipt['advance'],'distinct paid',len(changed),'losses',n,'extra',downstream,flush=True)


def assessment(feeds):
    p=plans(feeds);g=_read(GATE)
    if g['protocol']!=_hash(PLAN) or not g['complete'] or not g['advance']:
        raise ValueError('Physical gate remains closed')
    checked=proof()
    if not checked['verified']:
        raise ValueError('Diversity witness did not pass independent actual replay')
    paths={k:ROOT/(k+'.json.gz') for k in MODES}
    for k,dest in paths.items():
        if not dest.exists() or len(_read(dest)['rows'])!=N:
            phase(k,feeds,p,dest)
    rows={}
    for k,path in paths.items():
        d=_read(path)
        if d['cards']!=p['practice'] or len(d['rows'])!=N:raise ValueError('Incomplete full course')
        rows[k]=d['rows']
        for ca,r in zip(d['cards'],d['rows'],strict=True):
            validate(ca,r)
            if r['memory']['before']!=r['memory']['after']:raise ValueError('Changed bank in frozen game')
    base=rows['stock']
    _write(FRESH,dict(protocol=_hash(PLAN),physical_gate=_hash(GATE),
        hashes={k:_hash(f) for k,f in paths.items()},own={k:summarize(p['practice'],r) for k,r in rows.items()},
        versus_stock={k:dict(delta=paired_delta([b['score']['learner']-a['score']['learner'] for a,b in zip(base,r,strict=True)]),
              matches=matched_subset(base,r)) for k,r in rows.items() if k!='stock'},
        versus_blind=paired_delta([b['score']['learner']-a['score']['learner'] for a,b in zip(rows['blind'],rows['diverse'],strict=True)])))


def proof():
    """Recheck issued actual witness arms without any policy or rendering."""
    s=_read(GATE);original=_read(ARCHIVE)
    if not s['complete'] or s['protocol']!=_hash(PLAN):
        raise ValueError('Incomplete matched rollout')
    if PROOF.exists():
        p=_read(PROOF)
        if p['screen']!=_hash(GATE):
            raise ValueError('Changed native witness')
        return p
    rows=[]
    requests=0
    useful=lambda r: r['diverse']['answered'] and r['diverse']['different'] and r['over_blind']['different']
    best_change=max((r for r in s['rows'] if r['diverse']['paid']),
                    key=lambda r:r['diverse']['outgoing_delta'],default=None)
    for r in s['rows']:
        spec=r['spec']
        a=r['arms']['stock']
        target=original['rows'][spec['index']]
        if digest_json(a['actions'])!=digest_json(target['actions'][:len(a['actions'])]):
            raise ValueError('The stock diagnostic was not an exact archived control')
        for side in r['arms'].values():
            for leg,request in enumerate(side['placements']['requested']):
                expected,kind=draw(spec['card'],leg,'random',None)
                if list(expected)!=request['target'] or request['draw']!=kind:
                    raise ValueError('The actual probe did not keep its ordinary independent draws')
                requests+=1
        selected=bool(useful(r))
        diagnostic=(r is best_change and r['diverse']['paid'] and r['diverse']['outgoing_delta']>1.e-7)
        if not (selected or diagnostic):
            continue
        with enabled():
            result={k: replay_case(original['ready'],'random',spec['card'],v|{'shot':target['shot']})
                    for k,v in r['arms'].items()}
        rows.append(dict(release=spec['card']['id'],qualifying=selected,arms=result))
    v=dict(screen=_hash(GATE),exact_archived_stock_prefixes=len(s['rows']),
        verified_exogenous_requests=requests,witnesses=rows,
        verified=any(r['qualifying'] for r in rows) and
            all(not a['clearance']['penetration_samples'] for r in rows for a in r['arms'].values()))
    _write(PROOF,v)
    return v


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','screen','proof','assessment'))
    a.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    x=a.parse_args()
    if x.stage=='proof':
        proof()
    else:
        {'seal':plans,'screen':screen,'assessment':assessment}[x.stage](x.feeds)
