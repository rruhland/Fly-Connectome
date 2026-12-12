from unittest.mock import patch
import numpy as np
from scripts.experimental import tt733_clock_games as G
from scripts.experimental.tt4_transfer_trial import _read


def test_no_native_point_reuse_if_wait_required():
    point = dict(windows=[dict(x=[.08,-1.04,.97,.22,-2.65,1.4])])
    with patch.object(G.I,'rebuild',side_effect=AssertionError):
        assert not G.reproduce(point,None,None,0,0,None,None)


def test_live_wait_and_encoder_feedback_against_independent_tape():
    # Restore a measured decision without state from any future control.
    p = G.K.check()
    case = p['jobs'][0][0]
    r = _read(G.K.path(case))['rows'][0]
    w = _read(G.Path(case['file']))['points'][case['point']]['windows'][r['leg']]
    with np.load(G.M.BANK) as data:
        m = G.M.Model(data)
    player = G.Player(m,G.C.Memory('drive'))
    player.tick = w['t']+10
    player.past = np.array(w['prev'])
    player.active = dict(start=w['t'],expired=False)
    player.windows = [dict(t=w['t'],ticks=[])]
    x,q,ref = [np.array(w[k]) for k in ('x','q','ref')]
    for j in range(r['delay']+1):
        u = player.command(x,q,ref,*m.limits)
        if j<r['delay']:
            np.testing.assert_array_equal(u,np.zeros(6))
        else:
            d = np.array(player.windows[0]['shifted'])
            expected = m.actor.act('optical',d[0],q,q,ref,m.limits)
            np.testing.assert_array_equal(u,expected)
    assert player.windows[0]['wait']==r['delay']
