import numpy as np
from scripts.continual import center_control as player,center_control_score as score


def test_preserve_early_commands_and_bound_late_rate():
    u = np.zeros((32,5))
    u[:8] = -.4
    limits = np.tile([[.05],[-1.],[1.]],(1,5))
    ref = np.vstack((np.zeros(5),np.cumsum(u*.05,axis=0)))
    out = player.apply(u,8,ref,np.full(5,.24),limits)
    np.testing.assert_array_equal(out[:8],u[:8])
    assert np.max(abs(out))<=.8
    np.testing.assert_allclose(out.sum(0)*.05,ref[-1]+.24)
    np.testing.assert_array_equal(player.apply(u,8,ref,np.zeros(5),limits),u)


def test_forecast_time_uses_only_public_clock():
    assert player.schedule([0.,0.,-.5,0.,0.,0.])==6
    assert player.schedule([0.,0.,.2,0.,0.,0.])==10
    assert player.schedule([0.,0.,.9,0.,0.,0.])==16


def test_rebuild_moves_and_verify_gained_and_displaced_awards():
    rec = score.report()
    assert not rec['advance']
    assert rec['counts']==dict(original=31,cap=30,stock=32,varied=32)
    for g in rec['groups']:
        for p in g.values():
            for k in ('credits','stable','hit'):
                z = p[k]
                assert z['count']==g['original'][k]['count']+len(z['gain'])-len(z['loss'])
