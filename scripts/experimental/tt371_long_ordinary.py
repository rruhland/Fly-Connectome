"""One additional fixed-dose ordinary course from the exact TT360 six-game checkpoint."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h, tt360_high_vs_ordinary as t
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt371_long_ordinary')
PLAN=ROOT/'protocol.json'
SIX=t.tape('ordinary-train')
ENTRANCE=t.SOURCE
LIVE=ROOT/'live.json.gz'
MID=ROOT/'live-12.json.gz'
G=h.GAME
DOSE=24
N=8
SEED=371021226


def subplan(scope):return ROOT/(scope+'-plan.json')


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=s for f,s in p['pins'].items()):raise ValueError('Pinned acting or physical source changed')
        for scope,deck in p['decks'].items():
            expected=dict(**deck,protocol_sha256=_hash(PLAN))
            if not subplan(scope).exists():_write(subplan(scope),expected)
            elif _read(subplan(scope))!=expected:raise ValueError('Continuing plan or held assignment changed')
        return p
    origin=t.verify_role('ordinary-train')
    refs={k:t.tape(k) for k in ('fresh-entry','fresh-ordinary-trained')}
    control={k:t.verify_role(k) for k in refs}
    older=t.seal()['decks']['fresh-ordinary']
    if any(d['cards']!=older['assessment'] for d in control.values()):raise ValueError('Wrong preassigned reused cohort')
    raw_reader=h.old.base.low.pool; raws=raw_reader.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=raw_reader.reference.candidate_pool()
    historical={}
    for f in G.manifests(before=371):
        historical[str(f)]=_hash(f)
        for c in G.fresh.records(_read(f)):
            i=c.get('id',c.get('release'))
            if isinstance(i,int) and i in raws:deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    excluded={c['id'] for c in origin['cards']+older['assessment']}
    deny.update(excluded)
    pool=[i for i in raw_reader.eligible(raws,deny,bounds) if i%16==4]
    rng=np.random.default_rng(SEED); chosen=[int(i) for i in rng.choice(pool,DOSE+N,replace=False)]
    def rand():
        while (n:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(n);return n
    def roster(ids):
        return [dict(raw_reader.card(i,'full',j,rand()),opening='random',profile='reach',reply_seed=rand())
                for j,i in enumerate(ids)]
    def deck(ids):return dict(assessment=roster(ids),shots={str(i):raw_reader.rotate(raws[i]) for i in ids},cap=G.CAP)
    practice=deck(chosen[:DOSE]);fresh=deck(chosen[DOSE:]);practice.update(practice=practice['assessment'],
                                                                          dose=10**8,min_practice_starts=DOSE)
    if len({t.digest(v) for d in (practice,fresh) for v in d['shots'].values()})!=DOSE+N:
        raise ValueError('Assigned duplicate physical launches')
    watched=[SIX,ENTRANCE,G.weights(SIX),G.weights(ENTRANCE),Path(__file__),Path(t.__file__),Path(h.__file__),
             Path(h.OP.__file__),Path(G.MP.__file__),Path(G.__file__),Path(h.old.base.native.driver.__file__),G.FEEDS,
             G.COURSE.OPTIC,G.MP.BANK,h.OP.ATLAS,h.OP.ROUTES,*h.OP.OFFER_SOURCES,t.PLAN,t.deck('fresh-ordinary'),
             *refs.values(),*(G.weights(f) for f in refs.values())]
    p=dict(schema='tt371-ordinary-plus-twenty-four-continuous-v1',pins={str(f):_hash(f) for f in watched},
           decks={'practice':practice,'fresh':fresh,'reuse':older},
           base=dict(six=str(SIX),entrance=str(ENTRANCE),reuse={k:str(f) for k,f in refs.items()}),
           assignments=dict(practice_games=DOSE,held_games=N,checkpoint_game=12,seed=SEED,
                            available_before_unopened_selection=len(pool),raw_id_congruence='4 modulo 16',
                            raw_fingerprints={str(i):t.digest(raws[i]) for i in chosen},
                            rotated_fingerprints={k:t.digest(v) for d in (practice,fresh) for k,v in d['shots'].items()},
                            excluded_archive_manifests=historical),
           question='Matched ordinary paid FIFO comparison for a separately specified causal continual update rule (TT372). '
                    'Prior TT287/291 8+21 and TT307 plus-12 under the same physical ordinary law already regressed later. '
                    'This is a fixed prospective replication starting at TT360’s actual six-game memory, not evidence that '
                    'endless FIFO should help. Continue independently in each role with the same 24 measured randomized '
                    'ordinary starts from the exact same six-game entrance. Already attained physical points are carried '
                    'chronologically within and across games, never reset. Equal assigned starts, not equal realized rewards. '
                    'The stock 240-alternating-return bound is only the existing safety cap, never a study shortening. '
                    'No filtering on legal feed, skill, outcome, duration or target, no changes to public resources, body '
                    'geometry, action search, provenance or ordinary opponent. New cards and their physical recordings and '
                    'RNG seeds were assigned before any of the new roles or training begins.',
           inference='Acquired model after first 12 additional physical points has exact public state provenance; practice '
                     'keeps all 24. Compare six vs final on the fresh 8 under frozen inference. Separately, report entrance, '
                     'after-six and final on the conditioned TT360 earlier eight with unchanged original controls; do not '
                     'combine those with fresh evidence. A terminal own fault, no far ball despite eligible feed, no legal '
                     'feed and stock safety caps are distinct. Differences can come from real experience dose and eviction '
                     'or the later actual balls a new outgoing shot creates. Do not attribute those conditioned later '
                     'matches across different trajectories or generalize from a single longest point.',
           decision='Promote a final endpoint over its six-game entrance only if the fresh median rises at least one own '
                    'return, count at five or more is not worse, paired wins exceed paired losses, own total rises after '
                    'omitting the largest absolute paired score change, and no exact previously paid+powered native '
                    'receipt is lost. Give matched context and descriptive intervals at n=8, no claim of stable 100.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT371 sealed',[(k,[c['id'] for c in p['decks'][k]['assessment']]) for k in ('practice','fresh')],flush=True)
    return seal()


def phase(name):
    p=seal();table={'practice':('practice',LIVE,SIX,True),
                   'fresh-six':('fresh',ROOT/'fresh-six.json.gz',SIX,False),
                   'fresh-final':('fresh',ROOT/'fresh-final.json.gz',LIVE,False),
                   'reuse-final':('reuse',ROOT/'reuse-final.json.gz',LIVE,False),
                   'fresh-middle':('fresh',ROOT/'fresh-middle.json.gz',MID,False)}
    layout,dest,source,live=table[name];deck=p['decks'][layout];plan=subplan(layout)
    if source==LIVE:validate_training(LIVE,DOSE)
    elif source==MID:validate_training(MID,12)
    if live and LIVE.exists() and len(_read(LIVE)['rows'])==12 and not MID.exists():
        # The native writer first commits the root checkpoint, then the standard
        # 12-point snapshot. Recover that exact boundary if interrupted between writes.
        validate_training(LIVE,12)
        G.weights(MID).write_bytes(G.weights(LIVE).read_bytes());MID.write_bytes(LIVE.read_bytes())
    def shots(f):
        if Path(f)!=G.FEEDS:raise ValueError('Changed measurement source')
        return {int(i):v for i,v in deck['shots'].items()}
    with (patch.object(G,'checked',lambda:deck),patch.object(G,'FORKS',()),patch.object(G,'CAP',deck['cap']),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt371-'+name,plan=plan,path=dest,source=source,draw_count=len(deck['assessment']),live=live)
    if live:
        result=validate_training(LIVE,DOSE);validate_training(MID,12)
    else:
        result=h.finished(dest,len(deck['assessment']))
    return result


def validate_training(path,n):
    p=seal(); data=_read(path); cards=p['decks']['practice']['practice']; base=_read(SIX)
    if (len(data['rows'])!=n or data['cards']!=cards or data['mode']!='live' or data['cap']!=G.CAP or
        data['carry_sha256']!=_hash(SIX) or data['plan_sha256']!=_hash(subplan('practice')) or
        data['checkpoint_sha256']!=_hash(G.weights(path))):
        raise ValueError('Training point or uninterrupted checkpoint is incomplete')
    with np.load(G.weights(SIX)) as six,np.load(G.weights(path)) as final:
        if int(final['serial'])!=int(six['serial'])+n:
            raise ValueError('Absolute paid course ordinal restarted')
    prior=base['rows'][-1]['memory']['after']
    for r,c in zip(data['rows'],cards[:n],strict=True):
        if (r['memory']['before']!=prior or r['shot']!=p['decks']['practice']['shots'][str(c['id'])] or
            r['placements']['card']!=c or any(q['portfolio']!=h.portfolio('ordinary',c,q['leg']) for q in r['placements']['requested']) or
            h.old.base.native.audit(r['events'],opening_side=1)!=r['score']):
            raise ValueError('Continuous state, actual scoring, measured launch or ordinary opposition changed')
        prior=r['memory']['after']
    return data


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','practice','fresh-six','fresh-final','reuse-final','fresh-middle'))
    stage=parser.parse_args().stage
    seal() if stage=='seal' else phase(stage)
