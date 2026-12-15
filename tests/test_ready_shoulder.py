import copy

import numpy as np
import pytest

from scripts.continual import award_clock as clock, net_cue as net, upward_crossing as up
from scripts.continual import ready_shoulder as ready


def test_gap_uses_earlier_public_award_only():
    pt = dict(windows=[dict(t=9),dict(t=81)],credit=[dict(t=40,legal=True)])
    assert clock.elapsed(pt,1)==41
    pt['credit'][0]['legal'] = False
    with pytest.raises(AssertionError):
        clock.elapsed(pt,1)
    rows = [dict(gap=41,low=True),dict(gap=42,low=False)]
    assert [v['lead'] for v in clock.stream(rows,'carry')[0]]==[1,0]


def test_early_prediction_cannot_use_own_later_target_or_reward():
    data = net._read(net.ROOT/'results.json')
    test = data['runs']['stand']['simple']
    for r in test:
        del r['guess']
    for k in net.ROLES:
        a = net.stream(data['train'],test,k)
        other = copy.deepcopy(test)
        for i in range(len(other)-1,-1,-1):
            other[i]['goal'] += 1.
            other[i]['won'] = not other[i]['won']
            b = net.stream(data['train'],other,k)
            assert b[i]['guess']==a[i]['guess']


def test_net_crossing_direction():
    a,b = np.zeros((2,6))
    a[1],b[1],b[4] = .12,.08,-3.
    assert net.crossing(a,b)
    assert not net.crossing(None,b)
    assert not net.crossing(b,a)
    b[4] = 1.
    assert not net.crossing(a,b)


def test_future_bounce_for_a_rising_ball_only_when_it_can_land_before_plane():
    x = [0.,.05,1.51,.3,-3.16,.18]
    assert net.projection(x)<.78<up.forecast(x)
    x[4] = -9.
    assert net.projection(x)==up.forecast(x)
    x[4],x[-1] = -3.,-.15
    assert net.projection(x)==up.forecast(x)


def test_commands_clamp_goal_and_step():
    assert ready.command(-1.74,.1,-1.75,1.)==.8
    assert ready.command(-.4,.1,-1.75,1.)==-.8
    assert ready.command(-.9,.1,-.9,1.)==0.
    assert ready.command(ready.TARGET,.1,-1.75,1.)==0.


def test_signal_receipts():
    for mod in (clock,net,up):
        assert mod.report()==net._read(mod.ROOT/'results.json')


def test_pilot_limits_and_receipts():
    from scripts.continual import ready_score as audit
    results = audit.report()
    assert not results['extend']
    assert results==net._read(ready.ROOT/'results.json')
    assert results['controls']==185
    assert [r['wins'] for r in results['rows']]==[[False,False],[True,True],[True,False],[False,False]]


def test_recovery_log_must_match_native_reference():
    from scripts.continual import ready_score as audit
    pt = net._read(ready.ROOT/'direct/fixed-00.json.gz')['points'][0]
    with np.load(ready.ROOT/'prepared.npz') as traces:
        z = traces['0_0']
    assert audit.verify_commands(pt,z)==53
    pt['credit'][0]['recovery'][0][1] += .01
    with pytest.raises(AssertionError):
        audit.verify_commands(pt,z)
