"""Use real wing-biased teaching, then assess under the unchanged reactive opponent."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt262_reachable_sectors as trial, tt263_reactive_opponent as opponent
from . import tt263_reactive_commission as stationary, tt264_reactive_games as baseline
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card, opening_candidates
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer
from .tt189_short_exposure import PRACTICE as SHORT

ROOT = Path('artifacts/tt267_wing_curriculum')
PLAN = ROOT/'protocol.json'
PRACTICE = ROOT/'wing.json.gz'
START = trial.BANKS['after_three']
GAME = trial.inner.game
FEEDS = GAME.FEEDS
TEACH_ROSTER = ('edge-right','wing-right','edge-left','wing-left','wing-right','wing-left')
WEIGHTS = (.17, .29, .44, .05, .05)
TRAIN_CAP, EXAM_CAP = 24, 240
HELD_N = 4
SEED = 267021226


def role_first(role):
    return 'core' if role.startswith('edge-') else role.split('-')[-1]


def teaching_portfolio(card_, leg):
    """Only change what physically qualified shots the far player requests first."""
    mode = card_['teacher_phase']
    seed = card_['seed'] if not leg else card_['reply_seed']
    r = np.random.default_rng([int(seed), int(leg), 267141])
    perm = np.argsort(r.exponential(size=len(opponent.SECTORS))/WEIGHTS, kind='stable')
    order = [opponent.SECTORS[i] for i in perm]
    if not leg:
        first = role_first(mode)
        order = [first] + [s for s in order if s != first]
    rows = []
    for rank, sector in enumerate(order):
        prm = np.random.default_rng([int(seed), int(leg), int(opponent.SECTORS.index(sector)), 267155])
        if sector == 'core':
            lo, hi = np.asarray(opponent.sector.CORE_AIM).T
            q = prm.uniform(lo,hi)
            side = (1. if mode.endswith('right') else -1.) if not leg and mode.startswith('edge-') else (
                1. if prm.random() < .60 else -1.)
            q[0] = side * prm.uniform(.17,.275)
            goal = q.tolist()
        else:
            # The certified outer anchors, jitter, speed bands and exact
            # native checks are inherited from the unmodified TT263 law.
            goal = opponent.sector_sample(sector,prm)
        rows.append(dict(rank=rank,sector=sector,target=goal))
    return rows


def enumerate_cards(doc):
    if isinstance(doc,list):
        for x in doc:
            yield from enumerate_cards(x)
    elif isinstance(doc,dict):
        if isinstance(doc.get('id'),int):
            yield doc
            return
        for k in ('cards','practice','assessment','held','card','fresh','paired','old','diagnostic','held_openings','held_replies'):
            if k in doc:
                yield from enumerate_cards(doc[k])


def seal():
    frozen = _read(START)
    if len(frozen['rows']) != 3 or _hash(trial.inner.stock.weights(START)) != frozen['checkpoint_sha256']:
        raise ValueError('The actual three-point starting bank is missing')
    docs = (START, trial.inner.SOURCE, trial.inner.PLAN, trial.PLAN, SHORT,
            stationary.PLAN, baseline.PLAN, trial.far.PROTOCOL,
            GAME.prior.mpc.BANK.with_suffix('.json'), GAME.prior.course.PRACTICE.with_suffix('.json'))
    assigned = [c for f in docs for c in enumerate_cards(_read(f))]
    used = {c['id'] for c in assigned} | set(_read(opponent.ATLAS)['source_releases'])
    seen_seed = {s for c in assigned for s in (c.get('seed'),c.get('reply_seed')) if s is not None}
    shots = measured_launches(FEEDS)

    def physical(i):
        return tuple(v for k,v in sorted(shots[i].items()) if k != 'id')

    seen = {physical(i) for i in used if i in shots}
    available = []
    for j in sorted(c['id'] for c in opening_candidates(shots)):
        if j in used or physical(j) in seen:
            continue
        available.append(j)
        seen.add(physical(j))
    rng = np.random.default_rng(SEED)
    IDs = rng.choice(available, len(TEACH_ROSTER)+HELD_N,replace=False)

    def seed():
        while (j := int(rng.integers(1,2**30))) in seen_seed:
            continue
        seen_seed.add(j)
        return j

    def make(index,release):
        return dict(card(int(release),'full',index,seed()),reply_seed=seed(),
                    profile='reach',opening='random')

    train = [dict(make(i,j),teacher_phase=mode) for i,(j,mode) in
             enumerate(zip(IDs[:len(TEACH_ROSTER)],TEACH_ROSTER,strict=True))]
    held = [make(i,j) for i,j in enumerate(IDs[len(TEACH_ROSTER):])]
    inputs = (*docs,trial.inner.stock.weights(START),Path(opponent.__file__),Path(opponent.sector.__file__),
              Path(__file__),opponent.ATLAS,opponent.ROUTES,FEEDS)
    plan = dict(schema='tt267-wing-biased-physical-teaching-v1',practice=train,assessment=held,
                teacher_weights=dict(zip(opponent.SECTORS,WEIGHTS,strict=True)),caps={'practice':TRAIN_CAP,'assessment':EXAM_CAP},
                initial_digest=frozen['rows'][-1]['memory']['after'], pinned={str(p):_hash(p) for p in inputs},
                excluded_releases=len(used), eligible_untested_here=len(available),
                teaching='Six online practice starts; explicitly declared 24 alternating-return exposure ceiling for this short course. First choices bridge inside the old core edge, then emphasize independently certified right and left wings. Later portfolios prefer the wings. True far non-delivery and near misses remain. Same finite opponent, no ball injection, resets within a point, or controller changes.',
                pairing='Freeze the original starting bank and the actual earned post-practice bank on four identical independent raw TT263 draws, each played to its ordinary stopping rule. This contrasts attained reward experience with no new practice, not an equal-dose claim against another training law. Release and physical recording fingerprints are disjoint across practice and held and from named near ancestry and TT261–264 panels. Original TT263 raw draws are not conditioned on test sector or outcome.',
                decision='Record every selected physical delivery, approximate actual arrival where optically-irrelevant public evaluator plane is present, actual paid and touches. The teaching-dose gate for held is at least two actually earned wing returns across two games. To claim a useful transfer pilot require at least one matched wing miss→legal conversion and no offsetting exact-match wing loss. Whole-game or core gains do not substitute.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError('Changed already-sealed teaching comparison')
    if not PLAN.exists():
        _write(PLAN,plan)
    print('assigned', [c['id'] for c in train], [c['id'] for c in held],flush=True)
    return plan


def checked():
    p = _read(PLAN)
    for f,h in p['pinned'].items():
        if _hash(Path(f)) != h:
            raise ValueError('Changed prospective input: '+f)
    return p


def did_learn_wing(rows):
    positives = [c for c in rows if any(v['near_landed'] and v['selected_sector'] in ('left','right')
                 for v in c['placements']['delivered'])]
    return len(positives)>=2


def descriptor(offer):
    line = offer['receive_line']
    return line['xyz'][0] if line else None


def metrics(doc, is_teaching):
    counts = defaultdict(Counter)
    scores = []
    unique_games = defaultdict(set)
    wing_clock = []
    choices = Counter()
    for c,r in zip(doc['cards'][:len(doc['rows'])],doc['rows'],strict=True):
        scores.append(r['score']['learner'])
        for j, req in enumerate(r['placements']['requested']):
            draw = teaching_portfolio(c,j) if is_teaching else opponent.portfolio(c,j)
            if req['portfolio'] != draw:
                raise ValueError('Unexpected law or draw observed from the far port')
            counts[req['sector']]['requested_first'] += 1
            if req['selected_sector'] is not None:
                counts[req['selected_sector']]['selected'] += 1
        for q in r['placements']['delivered']:
            sector = q['selected_sector']
            count = counts[sector]
            count['offered'] += 1
            count['paid'] += bool(q['near_landed'])
            count['touch'] += bool(q['near_contact'])
            unique_games[sector].add(c['id'])
            x = descriptor(q)
            if x is not None:
                count['measured_at_y_minus_1_10'] += 1
                count['actual_abs_x_ge_0_28_at_y_minus_1_10'] += abs(x) >= .28
                count['paid_actual_abs_x_ge_0_28_at_y_minus_1_10'] += abs(x) >= .28 and bool(q['near_landed'])
            if sector in ('left','right'):
                wing_clock.append(dict(id=c['id'],leg=q['leg'],side=sector,paid=bool(q['near_landed']),
                                       paid_fragment_count=r['planner'].get('credited_fragments',0)))
        choices[str(r['events'][-1]['kind'])] += 1
    for k,v in counts.items():
        v['distinct_releases'] = len(unique_games[k])
    return dict(scores=scores, sectors=dict(counts), wing_offers=wing_clock, ends=dict(choices))


def output(role):
    return PRACTICE if role == 'practice' else ROOT/(role+'.json.gz')


def play(role):
    p = checked()
    training = role == 'practice'
    previous = START if role != 'carried' else PRACTICE
    deck = 'practice' if training else 'assessment'
    if not training:
        d = _read(PRACTICE)
        if len(d['rows']) != len(p['practice']) or not did_learn_wing(d['rows']):
            raise ValueError('The small actual wing-practice gate did not pass')
    out = output(role)
    if out.exists() and len(_read(out)['rows']) == len(p[deck]):
        return
    args = argparse.Namespace(n=len(p[deck]),mode='live' if training else 'frozen',
                              deck=deck,cap=p['caps'][deck],feeds=FEEDS,resume=out.exists())
    prep = patch.object(opponent,'portfolio',teaching_portfolio) if training else nullcontext()
    with prep,patch.object(GAME,'full',opponent):
        GAME.evaluate(args,previous,PLAN,out,'full',ContinuePlayer)


def arrival_identity(offer):
    return digest_json([offer['far_contact'],offer['near_bounce']])


def pairs(a,b):
    counts = defaultdict(Counter)
    rows = []
    for card_, x, y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        old = {arrival_identity(o):o for o in x['placements']['delivered']}
        found = []
        for q in y['placements']['delivered']:
            code = arrival_identity(q)
            if code not in old:
                continue
            was = old[code]
            if was['selected_sector'] != q['selected_sector'] or was['leg'] != q['leg']:
                raise ValueError('Exact physical arrival changed sector identity')
            tag = f"{int(was['near_landed'])}_to_{int(q['near_landed'])}"
            counts[q['selected_sector']][tag] += 1
            found.append(dict(leg=q['leg'],sector=q['selected_sector'],pay=tag,
                              touch=[bool(was['near_contact']),bool(q['near_contact'])],sha256=code))
        rows.append(dict(id=card_['id'],near=[x['score']['learner'],y['score']['learner']],
                         far=[x['score']['opponent'],y['score']['opponent']],matches=found))
    wing_gains=sum(counts[s]['0_to_1'] for s in ('left','right'))
    wing_losses=sum(counts[s]['1_to_0'] for s in ('left','right'))
    return dict(games=rows, by_exact_incoming=dict(counts), wing_gains=wing_gains,
                wing_losses=wing_losses, passed=bool(wing_gains and wing_losses==0))


def report():
    p = checked()
    d = _read(PRACTICE)
    if d['cards'] != p['practice'] or len(d['rows']) != len(p['practice']):
        raise ValueError('Incomplete short course')
    before = p['initial_digest']
    rowbank = before
    for r in d['rows']:
        if r['memory']['before'] != rowbank:
            raise ValueError('Near learner memory failed to carry')
        rowbank = r['memory']['after']
    result = dict(practice=metrics(d,True), before=before, after=rowbank, held_allowed=did_learn_wing(d['rows']))
    if all(output(k).exists() for k in ('entry','carried')):
        banks = dict(entry=before,carried=rowbank)
        docs = {k:_read(output(k)) for k in banks}
        for role,doc in docs.items():
            if doc['cards'] != p['assessment'] or len(doc['rows']) != len(doc['cards']):
                raise ValueError('Incomplete held paired test')
            if any(r['memory']['before'] != banks[role] or r['memory']['after'] != banks[role] for r in doc['rows']):
                raise ValueError('Reported frozen checkpoint had live updates')
            result[role] = metrics(doc,False)
        result['paired'] = pairs(docs['entry'],docs['carried'])
    _write(ROOT/'results.json',result)
    print('teaching',result['practice']['scores'], result['practice']['sectors'],
          'held eligible',result['held_allowed'],'paired',result.get('paired'),flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','practice','entry','carried','report','all'))
    stage = parser.parse_args().stage
    if stage == 'seal':
        seal()
    elif stage == 'report':
        report()
    elif stage == 'all':
        play('practice')
        result=report()
        if result['held_allowed']:
            for role in ('entry','carried'):
                play(role)
            report()
    else:
        play(stage)
