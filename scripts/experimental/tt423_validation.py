"""Prospective wider-opponent comparison of a frozen state-history readout."""
import sys
from unittest.mock import patch

import numpy as np

from . import tt423_state_history as learned
from .tt4_transfer_trial import _hash, _read, _write

assay = learned.assay
ROOT = learned.ROOT / 'fresh'
PLAN = ROOT / 'protocol.json'


def assign():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True,parents=True)
    pool = assay.center.mixed.h.old.base.low.pool
    raw = pool.measured_launches(assay.G.FEEDS)
    _, _, seeds, denied, limits, _ = pool.reference.candidate_pool()
    for path in assay.G.manifests(before=423):
        for r in assay.G.fresh.records(_read(path)):
            idx = r.get('id',r.get('release'))
            if isinstance(idx,int):
                denied.add(idx)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    rng = np.random.default_rng(4230312)
    candidates = np.array([i for i in pool.eligible(raw,denied,limits) if i%16==9])
    rng.shuffle(candidates)
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(v)
        return v
    bounds = assay.center.core.BOUNDS[0]
    groups = [0]*4
    cards = []
    for i in map(int,candidates):
        card = dict(pool.card(i,'full',len(cards),seed()), opening='random', profile='reach',reply_seed=seed())
        req = assay.wider.wider.STOCK_DRAW(card,0)[0]
        group = int(np.clip(4*(req-bounds[0])/(bounds[1]-bounds[0]),0,3))
        if groups[group] == 8:
            continue
        groups[group] += 1
        cards.append(card)
        if len(cards)==32:
            break
    if groups!=[8]*4:
        raise ValueError('Unfilled lateral enrollment')
    deck = ROOT / 'assessment-plan.json'
    _write(deck,dict(assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},cap=assay.G.CAP))
    protocol = dict(source=_hash(assay.wider.MODEL), history=_hash(learned.MODEL), decks={'assessment':_hash(deck)},
                    decision='Assess the entire 32-release panel, eight independent requested opening x per quartile. '
                             'Validation starts excluded all prior measure identifiers and seeds. No model refit or selection.')
    _write(PLAN, protocol)
    return protocol


def play(role):
    plan = assign()
    if _hash(learned.MODEL) != plan['history']:
        raise ValueError('History model changed')
    factory = (lambda _:learned.Pupil()) if role=='history' else (lambda _:assay.lesson.Carried(assay.wider.MODEL))
    with patch.object(assay,'ROOT',ROOT), patch.object(assay,'enroll',lambda:plan), patch.object(assay,'Trim',factory):
        assay.run('assessment',role,None)


def grade():
    for name, root, entry in [('development',learned.ROOT,assay.ROOT), ('fresh',ROOT,ROOT)]:
        tapes = {r:_read(p / f'assessment-{r}.json.gz') for r,p in [('entry',entry),('history',root)]}
        deck = _read(root/'assessment-plan.json')
        stats={}
        for r,t in tapes.items():
            if t['cards']!=deck['assessment'] or len(t['rows'])!=len(t['cards']):
                raise ValueError('Incomplete comparison')
            if any(z['tt386']['runtime_training_only_observer'] or z['tt386']['candidate_rollouts'] or z['planner'] or z['searches'] for z in t['rows']):
                raise ValueError('Unexpected near-side teacher')
            with patch.object(assay.center,'central_draw',assay.wider.wider.STOCK_DRAW):
                m=assay.wider.recovery.grading.metrics(t)[0]
            stats[r]={k:m[k] for k in ('total','score','median','zero','maximum','at_least_five','at_least_ten','terminal','phase')}
        changes=[]
        for c,left,right in zip(deck['assessment'],tapes['entry']['rows'],tapes['history']['rows'],strict=True):
            receipts=[z['placements']['delivered'] for z in (left,right)]
            if bool(receipts[0]) != bool(receipts[1]):
                raise ValueError('Opening availability changed')
            exact = bool(all(receipts) and assay.wider.recovery.arrival(left['events'],receipts[0][0])==assay.wider.recovery.arrival(right['events'],receipts[1][0]))
            changes.append(dict(id=c['id'], exact_opening=exact, opening=[bool(s[0]['near_landed']) if s else None for s in receipts],
                                scores=[x['score']['learner'] for x in (left,right)]))
        _write(root/'comparison.json',dict(roles=stats,pairs=changes))
        print(name, [(r,s['total'],s['median'],s['zero'],s['at_least_five']) for r,s in stats.items()])


if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='assign':
        assign()
    elif stage=='grade':
        grade()
    elif stage in ('history','entry'):
        play(stage)
