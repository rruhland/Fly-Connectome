"""Frozen, release-disjoint confirmation of the two exact TT267 motor banks."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt267_wing_curriculum as previous
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card, opening_candidates
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt268_wing_confirmation')
PLAN = ROOT/'protocol.json'
N = 12
SEED = 268021226
GAME = previous.GAME
OPPONENT = previous.opponent
BANKS = {'entry':previous.START,'carried':previous.PRACTICE}
OTHER = tuple(Path(f) for f in (
    'artifacts/tt243_full_table/protocol.json',
    'artifacts/tt247_progressive_table/protocol.json',
    'artifacts/tt250_retained_motion/protocol.json',
    'artifacts/tt255_intermediate_transfer/protocol.json',
    'artifacts/tt260_reachable_transfer/protocol.json',
    'artifacts/tt216_long_online_course/protocol.json',
))


def seal():
    """No preview of actual ball paths, delivered sectors, model or scores."""
    p = previous.checked()
    inputs = [Path(f) for f in p['pinned']]
    line = [previous.PLAN, *[f for f in inputs if f.name.endswith(('.json','.json.gz'))
                              and f not in (previous.FEEDS, OPPONENT.ATLAS, OPPONENT.ROUTES)],
            *[f for f in OTHER if f.exists()]]
    roster = [c for f in line for c in previous.enumerate_cards(_read(f))]
    excluded = {c['id'] for c in roster} | set(_read(OPPONENT.ATLAS)['source_releases'])
    seeds = {s for c in roster for s in (c.get('seed'),c.get('reply_seed')) if s is not None}
    shots = measured_launches(previous.FEEDS)

    def fingerprint(j):
        return tuple(v for k,v in sorted(shots[j].items()) if k!='id')

    unavailable = {fingerprint(j) for j in excluded if j in shots}
    available = []
    for j in sorted(r['id'] for r in opening_candidates(shots)):
        if j in excluded or fingerprint(j) in unavailable:
            continue
        unavailable.add(fingerprint(j))
        available.append(j)
    if len(available) < N:
        raise ValueError('Need 12 genuinely distinct fresh physical measurements')
    rng = np.random.default_rng(SEED)
    ids = rng.choice(available,N,replace=False)

    def seed():
        while (i := int(rng.integers(1, 2**30))) in seeds:
            continue
        seeds.add(i)
        return i

    d = [dict(card(int(j),'full',i,seed()),reply_seed=seed(),profile='reach',opening='random')
         for i,j in enumerate(ids)]
    more = [*BANKS.values(), *[previous.trial.inner.stock.weights(v) for v in BANKS.values()],
            previous.PLAN, Path(previous.__file__), Path(__file__), Path(OPPONENT.__file__),
            Path(OPPONENT.sector.__file__), OPPONENT.ATLAS, OPPONENT.ROUTES, previous.FEEDS]
    manifest = dict(schema='tt268-confirmation-same-frozen-raw-tt263-v1',seed=SEED,assessment=d,cap=240,
                    banks={k:_hash(v) for k,v in BANKS.items()},
                    pinned={str(f):_hash(f) for f in {*line,*more}},
                    excluded_ids=len(excluded),physical_eligible=len(available),
                    first_panel_overlap=0,
                    design='Twelve independent measured releases, distinct by recorded physical launch vector from TT267 and the named preceding curriculum and examined decks. Source sections pin those exclusions. Uniform without replacement after the old legal release envelope, not seen gameplay. Fresh independent opening and subsequent seeds with the original TT263 weighted reactive rule and no sector conditioning. Compare the unchanged exact frozen bank before and after the six TT267 practices, full complete physical points. No additional training and no favorable replay selection.',
                    evidence='Score all draws and same actual left/right flights independently, reporting misses, losses, physically delivered sectors and shared optimal opportunities. Physically identical far impact and near bounce defines an exact matched arrival; later opponent distributions may change legitimately. Include wins, losses, unchanged, zeros, median, tails, and both players. A higher overall score is not evidence of a specific wing gain.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=manifest:
        raise ValueError('Confirmation assignment changed')
    if not PLAN.exists():
        _write(PLAN,manifest)
    print('sealed independently without physics', [c['id'] for c in d],flush=True)


def checked():
    p = _read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pinned'].items()):
        raise ValueError('Frozen preassigned confirmation inputs changed')
    return p


def play(role):
    p = checked()
    # The only condition to start is the prospective, independently replayed
    # pilot result. It cannot choose any of the already fixed new cards.
    w = _read(previous.ROOT/'native-witness.json')
    if not all(r['launches']==1 and r['clearance']['penetration_samples']==0 for r in w['audit']):
        raise ValueError('Pilot did not yield a replayed legal and clear matched rescue')
    out = ROOT / (role+'.json.gz')
    if out.exists() and len(_read(out)['rows'])==len(p['assessment']):
        return
    args = argparse.Namespace(n=len(p['assessment']),mode='frozen',deck='assessment',
                              cap=p['cap'],feeds=previous.FEEDS,resume=out.exists())
    with patch.object(GAME,'full',OPPONENT):
        GAME.evaluate(args,BANKS[role],PLAN,out,'full',ContinuePlayer)


def distribution(rows):
    points = [r['score']['learner'] for r in rows]
    far = [r['score']['opponent'] for r in rows]
    return dict(games=len(rows), all_learner=points, all_opponent=far, total_near=sum(points),total_far=sum(far),
                longest=max(points,default=0),median=float(np.median(points)), zeros=points.count(0),
                fraction_at_least={str(n):sum(k>=n for k in points)/len(points) for n in (1,5,15,30,100)},
                measured_cpu_s=sum(r['runtime_cpu_s'] for r in rows))


def report():
    p = checked()
    source = {k:_read(f) for k,f in BANKS.items()}
    raw = {role:_read(ROOT/(role+'.json.gz')) for role in BANKS}
    outcome = {}
    for role,d in raw.items():
        if d['cards']!=p['assessment'] or len(d['rows'])!=len(p['assessment']):
            raise ValueError('Need all 12 scheduled points in both arms')
        end = source[role]['rows'][-1]['memory']['after']
        if any(r['memory']['before']!=end or r['memory']['after']!=end for r in d['rows']):
            raise ValueError('Training or broken ancestry on explicit frozen examination')
        outcome[role] = dict(metrics=previous.metrics(d,False),whole_games=distribution(d['rows']))
    m = previous.pairs(raw['entry'],raw['carried'])
    signed = [r['near'][1]-r['near'][0] for r in m['games']]
    m['improved_games'] = sum(v>0 for v in signed)
    m['regressed_games'] = sum(v<0 for v in signed)
    m['unchanged_games'] = signed.count(0)
    m['sum_delta'] = sum(signed)
    m['same_physical_opening'] = sum(any(x['leg']==0 for x in r['matches']) for r in m['games'])
    rec = dict(protocol_sha256=_hash(PLAN),evaluation=outcome,paired=m)
    _write(ROOT/'results.json',rec)
    print({k:x['whole_games'] for k,x in outcome.items()},
          m['by_exact_incoming'], {'gains':m['wing_gains'],'losses':m['wing_losses'],'passes_pilot_gate':m['passed']},
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','entry','carried','report','all'))
    stage=parser.parse_args().stage
    if stage=='seal':
        seal()
    elif stage=='report':
        report()
    elif stage=='all':
        for role in BANKS:
            play(role)
        report()
    else:
        play(stage)
