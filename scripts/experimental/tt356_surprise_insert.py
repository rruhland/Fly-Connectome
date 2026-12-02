"""Thin only confidently handled paid episodes in a continuous stock FIFO learner."""
from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt356_surprise_insert')
PLAN=ROOT/'protocol.json'
LIVE=ROOT/'live.json.gz'
G=h.GAME
DT=1/60.
SEED=356021226
FRESH=6


class Local:
    def __init__(self):self.cells={}

    def key(self, p):
        return int(np.clip((p[0]+.55)/.275,0,3)),int(p[2]>=1.10)

    def stamp(self, notes):
        notes=notes[:2]
        key=self.key(notes[0]['p']) if notes else None
        past=list(self.cells.get(key,()))
        a=[bool(n.get('legal_trials') and n.get('chosen')) for n in notes]
        reason=('recent_misses' if past.count(False)>=2 else 'early_accepted' if any(a) else
                'two_weak' if len(notes)==2 else 'one_weak' if len(notes)==1 else 'no_search')
        return dict(cell=list(key) if key is not None else None,history_before=past,found=[n['tick'] for n in notes],
                    accepted=a,reason=reason,normal_credit=reason!='early_accepted')

    def append(self, record):
        k=record['cell']
        if k is None:return
        key=tuple(k); prior=self.cells.setdefault(key,deque(maxlen=4))
        if list(prior)!=record['history_before']:raise ValueError('Outcomes would change earlier local experience')
        prior.append(record['paid'])

    def digest(self):
        parts=[[*k,list(v)] for k,v in sorted(self.cells.items())]
        return digest_json(parts)


def preflight():
    f=h.tape('live'); d=_read(f); local=Local(); result=[]
    with np.load(G.weights(f)) as w:
        tags=Counter(map(literal_eval,w['tags']))
        start=int(w['serial'])-len(d['rows'])
    for i,r in enumerate(d['rows'],1):
        rank=0; lower=0.
        for j,o in enumerate(r['placements']['delivered']):
            paid=o['near_landed']
            stop=(next(e['time'] for e in r['events'] if e['kind']=='legal_return' and e['side']==1 and
                       e['time']>o['near_bounce']['time']) if paid else r['events'][-1]['time'])
            note=[s for s in r['searches'] if lower<=s['tick']*DT<=stop]
            state=local.stamp(note)
            if paid:rank+=1
            n=tags[('live',start+i,rank)] if paid else 0
            result.append(dict(release=r['shot']['id'],leg=j,offered=True,paid=bool(paid),original=n,
                               model_thin=n if state['normal_credit'] else min(n,1),public=state))
            local.append(dict(**state,paid=bool(paid)))
            lower=stop+1e-9
    if sum(v['original'] for v in result)!=sum(r['planner'].get('credited_fragments',0) for r in d['rows']):
        raise ValueError('Archived training preflight does not recover exact true earned rows')
    return result


def fresh():
    pool=h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS)
    _,_,seeds,exclude,bounds,_=pool.reference.candidate_pool()
    hp=h.seal()
    exclude.update(hp['excluded_ids'])
    for items in hp['layouts'].values():
        for v in items['assessment']:
            exclude.add(v['id']);seeds.update([v['seed'],v['reply_seed']])
    for f in G.manifests(before=356):
        for v in G.fresh.records(_read(f)):
            i=v.get('id',v.get('release'))
            if isinstance(i,int) and i in raw:exclude.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    rng=np.random.default_rng(SEED)
    ids=rng.choice(sorted(pool.eligible(raw,exclude,bounds)),FRESH,replace=False)
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(n);return n
    cards=[dict(pool.card(int(i),'full',k,seed()),opening='random',profile='reach',reply_seed=seed()) for k,i in enumerate(ids)]
    return dict(assessment=cards,shots={str(i):pool.rotate(raw[int(i)]) for i in ids},cap=G.CAP)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=c for f,c in p['pins'].items()):raise ValueError('Fixed comparison provenance changed')
        return p
    hp=h.seal()
    files=[h.PLAN,h.tape('live'),G.weights(h.tape('live')),h.SOURCE,G.weights(h.SOURCE),h.path_for('practice'),
           h.path_for('ordinary'),h.path_for('later'),Path(__file__),Path(h.__file__),G.COURSE.OPTIC,G.FEEDS]
    data=preflight();m=fresh()
    z=dict(pins={str(f):_hash(f) for f in files},practice=hp['layouts']['practice'],
           assessments={k:hp['layouts'][k] for k in ('later','ordinary')},fresh_unopened=m,
           archive_preflight=data,design='Public insertion-only experiment. At actual own award keep all native '
              'generated earned fragments if the first two stock searches did not admit a usable legal candidate '
              'or if the same optically observed lane/height cell has two actual misses in its previous four '
              'resolved receipts. Do not treat absence of a search as two observed weak searches. Otherwise '
              'keep only one median-chronological ordinary real fragment. Unknown preview sends normal credit. '
              'A miss changes only the four-outcome cell history, and only on a genuine far award then actual point '
              'end without own pay. No hit on a miss, no changing lookup/read ranking, opponent, or candidate budget.',
           law='Identical intact TT352 six mixed later-high practice games with ordinary first replies and literal '
               'fallbacks. Compare to its exact attained FIFO live control from the same entrance. Same release '
               'starts does not imply same later actual incoming after commands diverge. Evaluate one frozen '
               'endpoint per roster of reused but practice-release-independent TT352 six later and six ordinary '
               'assignments. A separate untouched six-start ordinary comparison is only unlocked by a material '
               'earlier benefit.',
           next_gate='On reused ordinary panel need paired own total ≥strictly +3 vs FIFO, median not worse than '
               'either frozen control, and at least three paired wins vs FIFO. Across both unchanged held laws, '
               'need at least one exact previous FIFO unreturned -> own paid + powered reply case and no exact '
               'formerly paid+answered FIFO arrival lost. Small outcomes are descriptive. No gate tuning.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,z)
    print('TT356 prepare',len(data),sum(r['paid'] for r in data),
          'original/thin',sum(r['original'] for r in data),sum(r['model_thin'] for r in data),
          'unopened',[c['id'] for c in m['assessment']],flush=True)
    return z


def train():
    p=seal(); sub=ROOT/'practice-plan.json'; doctrine=dict(**p['practice'],parent=_hash(PLAN))
    if sub.exists() and _read(sub)!=doctrine:raise ValueError('Actual training chronology changed')
    if not sub.exists():_write(sub,doctrine)
    local=Local();cursor=0
    if LIVE.exists():
        prev=_read(LIVE)['rows']
        for r in prev:
            for q in r['tt356']['outcomes']:local.append(q)
            if local.digest()!=r['tt356']['ending_local_digest']:raise ValueError('Noncausal replay of local outcome history')
        cursor=len(prev)
    orig=G.MP.play
    def tapped(*a,**kw):
        nonlocal cursor
        env,c,model=(a[i] for i in (0,7,10)); step=env.exchange; native_keep=model.priors.keep
        attempts=[];offset=0; scored_by_far=0; retired=False; pay=0
        start=local.digest()
        if c!=doctrine['practice'][cursor]:raise ValueError('Wrong actual practice start')

        def exchange(*a,**kw):
            nonlocal scored_by_far,retired
            x=step(*a,**kw)
            scored_by_far+=sum(e['kind']=='legal_return' and e['side']==-1 for e in x[-1]['events'])
            retired=bool(x[2] and not x[3])
            return x

        def keep(old,tag):
            nonlocal offset,pay
            if list(tag)!=['live',model.serial,pay+1] or scored_by_far!=pay+1:
                raise ValueError('Credit must follow exactly one genuine publicly awarded receive')
            s=local.stamp(model.notes[offset:]); offset=len(model.notes)
            existing=model.priors.online; layer=deque()
            try:
                model.priors.online=layer;n=native_keep(old,tag)
            finally:model.priors.online=existing
            if n!=len(layer) or any(v[2]!=tag for v in layer):
                raise ValueError('Changed native capture of earned fragments')
            insert=list(layer) if s['normal_credit'] else ([layer[(n-1)//2]] if n else [])
            existing.extend(insert)
            outcome=dict(**s,paid=True,original_candidates=n,written=len(insert),offer_index=pay,tag=list(tag),
                         kept_native_indices=list(range(n)) if s['normal_credit'] else ([(n-1)//2] if n else []))
            local.append(outcome);attempts.append(outcome);pay+=1
            return len(insert)

        with patch.object(model.priors,'keep',keep),patch.object(env,'exchange',exchange):
            r=orig(*a,**kw)
        if (r['score']['learner'],r['score']['opponent'])!=(pay,scored_by_far) or r['planner'].get('credited_fragments',0)!=sum(v['written'] for v in attempts):
            raise ValueError('The public account did not match the independent native referee')
        if retired and scored_by_far==pay+1:
            s=dict(**local.stamp(model.notes[offset:]),paid=False,original_candidates=0,written=0,offer_index=pay,tag=None,
                   kept_native_indices=[])
            local.append(s);attempts.append(s)
        if any(q['portfolio']!=h.portfolio('mixed',c,q['leg']) for q in r['placements']['requested']):
            raise ValueError('Practice changed the genuine TT352 opposition')
        r['tt356']=dict(outcomes=attempts,starting_local_digest=start,ending_local_digest=local.digest(),
                       actual_public_outcomes=len(attempts),live_code=_hash(Path(__file__)))
        cursor+=1
        print('TT356 live',c['id'],r['score']['learner'],r['score']['opponent'],
              sum(x['written'] for x in attempts),Counter(x['reason'] for x in attempts),flush=True)
        return r
    def shots(path):
        if Path(path)!=G.FEEDS:raise ValueError('Changed measured releases')
        return {int(i):v for i,v in doctrine['shots'].items()}
    with (h.opponent('mixed'),patch.object(G,'checked',lambda:doctrine),patch.object(G,'CAP',doctrine['cap']),
          patch.object(G,'FORKS',()),patch.object(G.MP,'measured_launches',shots),patch.object(G.MP,'play',tapped),
          patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt356-live',plan=sub,path=LIVE,source=h.SOURCE,draw_count=len(doctrine['practice']),live=True)
    _read(ROOT/'practice-plan.json')
    print('TT356 live early context',local.digest(),flush=True)


def frozen(phase):
    p=seal();h.finished(LIVE,len(p['practice']['practice']))
    dest=h.tape; role=phase+'-carried'
    def tape(k):
        if k=='live':return LIVE
        if k==role:return ROOT/(phase+'-retained.json.gz')
        return dest(k)
    with patch.object(h,'tape',tape):
        return h.run(role)


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('seal','train','later','ordinary','all'));k=s.parse_args().stage
    if k=='seal':seal()
    if k in ('train','all'):train()
    if k in ('later','all'):frozen('later')
    if k in ('ordinary','all'):frozen('ordinary')
