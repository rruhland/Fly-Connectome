"""Preassign a small independent reversible-preparation comparison. No controller runs."""
from pathlib import Path

import numpy as np

from . import tt328_continuous_feedback as base, tt332_rejoin_diagnostic as audit
from .tt4_transfer_trial import _hash,_read,_write

PLAN=audit.ROOT/'prospective.json'
SEED=332021226
N=8


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['source_pins'].items()):
            raise ValueError('Immutable prospective measurement changed')
        return p
    ref=base.sources.reference; measurements=ref.measured_launches(ref.FEEDS)
    _,_,old,deny,bounds,_=ref.candidate_pool()
    histories=sorted(base.STOCK.manifests(before=333))
    for f in histories:
        for r in base.STOCK.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if i in measurements:deny.add(i)
            old.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    deny.update(audit.CASES)
    pool=base.sources.eligible(measurements,deny,bounds)
    rng=np.random.default_rng(SEED)
    order=sorted(pool,key=lambda i:base.sources.rotate(measurements[i])['pos_x'])
    ids=[int(i) for bracket in np.array_split(order,4) for i in rng.choice(bracket,N//4,replace=False)]
    rng.shuffle(ids)
    def seed():
        while (i:=int(rng.integers(1,2**30))) in old:continue
        old.add(i);return i
    cards=[dict(base.sources.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    src=[ref.FEEDS,base.PLAN,base.SOURCE,base.STOCK.weights(base.SOURCE),audit.RESULT,
         Path('scripts/experimental/tt330_tracking_preparation.py'),Path(base.STOCK.opponent.__file__)]
    p=dict(schema='tt332-reserve-ordinary-assignment-1',status='assignment_only_no_actor_or_physical_results',seed=SEED,
           assessment=cards,shots={str(i):base.sources.rotate(measurements[i]) for i in ids},
           original_measurements={str(i):measurements[i] for i in ids},bounds=bounds.tolist(),cap=base.CAP,
           excluded_measurement_ids=sorted(deny),historical_manifest_sha256={str(f):_hash(f) for f in histories},
           source_pins={str(f):_hash(f) for f in src},
           roles=['ordinary stock frozen','same frozen learner plus reversible geometry-only preparation'],
           fixed_design='Use the TT330 public cue and relative patch target, but compare projected progress on each of two '
                        'fresh optical fits against the same causal current stock intent. Only act if the smaller gain '
                        'outweighs their positional disagreement after projecting the proposed actuator direction. '
                        'In the projection, preserve a rail-saturated stock axis that is already moving away from '
                        'the alternative residual. Bound cumulative deviation so a frozen-current-intent reference '
                        'remains joinable with unused signed hardware slew over the next stock lease. This is a model '
                        'of a recoverable route, not permission to use factual future stock actions. Released phases, '
                        'lateral side and case identity do not set the threshold. Same public score-driven rearming and '
                        'handback, same actuator limits, no donor, late memory writes, or case-specific overrides.',
           primary='A fresh matched first legal powered conversion with no lost matched stock paid opening and a '
                   'nonzero bounded actual change must precede claims about useful recovery. Report all alters, '
                   'real untouched/contact faults, physical deliveries, ordinary whole-point median/thresholds, '
                   'and whether gain-vs-uncertainty and prior reserve were active. Stop if projected progress '
                   'is nonpositive or negligible across varied honest causal cue conditions. Do not fit thresholds '
                   'on TT328, TT330 or these assigned outcomes.')
    _write(PLAN,p)
    print([c['id'] for c in cards],flush=True)
    return p


if __name__=='__main__':
    seal()
