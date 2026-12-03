"""Grade the paired whole-game direct joint-rate test from native tapes."""
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import tt421_joint_trim as train
from .tt4_transfer_trial import _hash, _read, _write


def report():
    roles = {}
    rows = {}
    deck = _read(train.ROOT / 'assessment-plan.json')
    for tag in ('entry', 'trained'):
        path = train.ROOT / ('assessment-' + tag + '.json.gz')
        tape = _read(path)
        if tape['cards'] != deck['assessment'] or len(tape['rows']) != len(tape['cards']):
            raise ValueError('Incomplete or mismatched assessment')
        scores = train.points(tape)
        rows[tag] = tape['rows']
        with patch.object(train.center, 'central_draw', train.wider.wider.STOCK_DRAW):
            grades = train.wider.recovery.grading.metrics(tape)[0]
        for row in rows[tag]:
            if row['searches'] or row['planner'] or row['tt386']['runtime_training_only_observer'] or row['tt386']['candidate_rollouts']:
                raise ValueError('Unexpected planner or training callback in held play')
        roles[tag] = {k: grades[k] for k in ('total','median','zero','at_least_five','at_least_ten','maximum','terminal')}
        roles[tag].update(path=path.name, sha256=_hash(path), scores=scores.tolist())

    pairs = []
    opening_transitions = Counter()
    for left, right in zip(rows['entry'], rows['trained'], strict=True):
        pair = [left['score']['learner'], right['score']['learner']]
        offerings = [r['placements']['delivered'] for r in (left,right)]
        if any(offerings):
            if not all(offerings) or len({train.wider.recovery.arrival(r['events'], o[0]) for r,o in zip((left,right),offerings,strict=True)}) != 1:
                raise ValueError('Changed opening delivery')
            paid = [bool(o[0]['near_landed']) for o in offerings]
            opening_transitions[str(tuple(paid))] += 1
        else:
            paid = None
        pairs.append(dict(release=left['shot']['id'], scores=pair, opening=paid))
    diffs = np.diff([p['scores'] for p in pairs], axis=1).ravel()
    result = dict(roles=roles, paired=pairs, exact_openings=dict(opening_transitions),
                  improved=int(sum(diffs>0)), shortened=int(sum(diffs<0)), tied=int(sum(diffs==0)),
                  training=_read(train.MODEL))
    _write(train.ROOT / 'results.json', result)
    print(roles, result['exact_openings'], result['improved'], result['shortened'])


if __name__=='__main__':
    report()
