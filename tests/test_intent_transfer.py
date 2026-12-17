from pathlib import Path
import numpy as np
from scripts.continual import intent_transfer as actor,intent_transfer_score as score


def test_retention_controls():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    f = np.arange(8)/8.
    base = actor.start()
    assert base.n==10
    for role,n in zip(actor.ROLES,(11,10,10,1),strict=True):
        a = actor.Rally(arm,role)
        a.begin(-1)
        if role!='wait':
            np.testing.assert_array_equal(base.read(f),a.policy.read(f))
        a.policy.observe(f,np.ones(5))
        assert a.policy.n==dict(fixed=10,reset=11,wait=1).get(role,11)
        a.begin(1)
        assert a.policy.n==n


def test_decks_distinct():
    files = set()
    for i in range(2):
        assert len(actor.deck_for(i,files)['assessment'])==16
    assert len(files)==3


def test_matched_first_reply_and_order():
    panels = [0]
    if actor._read(actor.ROOT/'0/results.json')['decision']['advance']:
        panels.append(1)
    for p in panels:
        folder = actor.ROOT/str(p)
        d = actor._read(folder/'results.json')
        assert all(actor.digest(k)==v and Path(k).is_file() for k,v in d['pins'].items())
        series = {k:actor._read(folder/k/f'live-{i}.json.gz')['games'] for i,k in enumerate(actor.ROLES)}
        for k,games in series.items():
            assert score.audit_updates(k,games)==d['updates'][k]
            assert score.measure(games)==d['stats'][k]
        for k,pair in d['pairs'].items():
            a,b = k.split('_')
            assert score.compare(series[a],series[b])==pair
        assert score.assess(d['pairs'])==d['decision']
        assert score.common_second(series)==d['ceiling']['current']
