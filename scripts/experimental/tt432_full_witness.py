"""Continue both demonstrated zero-to-five training games to a natural decision."""
from unittest.mock import patch

import numpy as np

from . import tt432_multireturn_feedback as course
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def extend(generation):
    profile=_read(course.ROOT/f'development-seed-g{generation}.json')
    plan=course.enroll()
    ident=profile['demonstrated_case']['id']
    case=next(c for v in plan['practice_batches'] for c in v if c['id']==ident)
    trial=_read(course.ROOT/f'generation-{generation}.json.gz')
    index=next(i for i,w in enumerate(trial['candidate_weights']) if np.array_equal(w,profile['weights']))
    target=next(r for r in trial['trials'][index] if r['id']==ident)
    baseline=next(r for r in _read(course.ROOT/'starting-controls.json.gz')['rows'] if r['id']==ident)
    folder=course.ROOT/'uncapped'/str(ident)
    folder.mkdir(exist_ok=True,parents=True)
    deck=dict(assessment=[case['card']],shots={str(ident):case['shot']},cap=plan['held']['cap'])
    roster=folder/'plan.json'; policy=folder/'policy.json'
    _write(roster,deck)
    _write(policy,dict(parent=_hash(course.ROOT/f'development-seed-g{generation}.json'),weights=profile['weights'],
                       full_course=True,application_eligible=True,context='known training-point duration witness only'))
    results={}
    with (patch.object(course.old,'ROOT',folder),patch.object(course.old,'HELD',roster),
          patch.object(course.old,'BEST',policy),patch.object(course.old,'seal',lambda:{'held':deck})):
        for role,source in [('zero',baseline),('trained',target)]:
            d=course.old.held(role); r=d['rows'][0]
            count=len(source['actions'])
            if not np.array_equal(r['actions'][:count],source['actions']):
                raise ValueError(f'Different actual command prefix for {ident}/{role}')
            if digest_json(r['events'][:len(source['events'])])!=digest_json(source['events']):
                raise ValueError('Different original physical outcome')
            if r['tt243']['stop']!='point' or r['tt386']['candidate_rollouts'] or r['searches'] or r['planner']:
                raise ValueError('Unexpected censor or runtime near planner')
            results[role]=dict(returns=r['score']['learner'],far=r['score']['opponent'],same_prefix_controls=count,
                               simulated_s=r['tt243']['native_game_s'],full_event_sha256=digest_json(r['events']))
    _write(folder/'results.json',results)
    print(ident,results,flush=True)


if __name__=='__main__':
    for g in (5,6):
        extend(g)
