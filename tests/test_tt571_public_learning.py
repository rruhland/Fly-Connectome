from scripts.experimental import tt571_public_online as P


def test_public_powered_followup_without_any_native_event_input():
    def w(t):return dict(t=t,mode='paired',feature=[1.,0.],explore=False,departure=[])

    x=dict(times=[1.5],ended=3.5,reason='arm_fault',windows=[w(60),w(180)])
    r,missing=P.records(x)
    assert not missing and [q['legal'] for q in r]==[1.,0.]
    assert r[0]['following']==0. and r[0]['powered']
    assert not r[1]['powered'] and r[1]['following'] is None

    x.update(reason='opponent_miss',windows=[w(60)])
    r,missing=P.records(x)
    assert not missing and r[0]['legal']==1. and r[0]['following'] is None
    assert r[0]['target']==1.


def test_missing_feed_and_ambiguous_observations_make_no_targets():
    def w(t):return dict(t=t,mode='absolute',feature=[1.],explore=True,departure=[])

    assert P.records(dict(times=[],ended=1.9,reason='no_playable_feed',windows=[w(60)]))==([],0)
    assert P.records(dict(times=[1.9],ended=2.,reason='opponent_miss',windows=[w(60),w(70)]))==([],2)
