from unittest.mock import patch

import numpy as np

from scripts.experimental import tt1901_wrist_audit as C
from scripts.experimental import tt1902_round_rebound as S
from scripts.experimental.tt4_transfer_trial import _read

T = C.T


def test_cold_actor_needs_no_table_checkpoint():
    z = _read(T.ROOT/f'{T.JOBS[0][0]}-cold.json.gz')
    with T.body(False),patch.object(T,'_read',side_effect=AssertionError), \
            patch.object(T.N.M.T,'_read',side_effect=AssertionError), \
            patch.object(np,'load',side_effect=AssertionError):
        actor = T.actor(C.survey(z['survey']),np.array(z['limits']),'cold',{})
        actor.begin('bounce')
        assert actor.bounce.e==.5 and actor.bounce.correction==0.
        assert not actor.calibration.count
        assert isinstance(actor.bounce.arm,T.N.Nominal)
        assert actor.bounce.arm.motion is None


def test_full_policy_matches_tt1830_at_public_interface():
    # Validate the minimal actor against the earlier table-state wrapper.
    z = _read(T.ROOT/f'{T.JOBS[0][0]}-full.json.gz')
    seed = T.W.JOBS[0][0]
    old = _read(T.W.ROOT/f'{seed}-wrist-drift.json.gz')
    actor = T.actor(C.survey(z['survey']),np.array(old['limits']),'full',T.check())
    actor.begin('bounce')
    for values,u in zip(old['history'],old['trial']['actions'],strict=True):
        assert actor.bounce.step(*(None if x is None else np.array(x) for x in values)).tolist()==u
    assert actor.bounce.state()==old['state']['bounce']


def test_matched_optics_and_verified_flights():
    out = C.analyze()
    assert out==_read(T.ROOT/'summary.json')
    assert set(s for s,k in T.JOBS).isdisjoint(s for s,k in T.W.JOBS)
    assert all(d not in T.W.PROFILES.values() for d in T.PROFILES.values())
    for group in out['rows']:
        for arm,(lens,fitted,impact) in T.ARMS.items():
            r = group[arm]
            assert r['count']==r['score']
            assert bool(r['lag_seconds'])==bool(fitted)
            assert r['censored']==(r['ticks']==270)


def test_rounding_replays():
    assert C.analyze(S)==_read(S.ROOT/'summary.json')
    assert S.check()['transfer']==.8
