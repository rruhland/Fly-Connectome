from unittest.mock import patch
import numpy as np
from scripts.experimental import tt729_bounce_native as N


def test_live_trigger_does_not_touch_preparatory_prefix():
    fit = N._read(N.B.MODEL)
    for delay in [False, True]:
        cls = N.player(fit)
        p = cls.__new__(cls)
        p.active = {'start': 91}
        p.shift = np.zeros((10, 5))
        h = [None]*14
        with patch.object(N.P.Player, 'command', return_value=np.zeros(6)):
            for j in range(7):
                p.tick = 91+j
                x = [.02, -.8, .93, .3, -4., -1. if delay and j==5 else 1.]
                q, ref = np.zeros(6), np.ones(6)*.03
                h.append(dict(x=x, q=q.tolist(), ref=ref.tolist()))
                p.command(x, q, ref, None, None, None)
                if j < 5+delay:
                    assert not p.shift.any()
                else:
                    np.testing.assert_array_equal(p.shift, N.B.shift(h, fit, 'bounce'))
                    assert p.shift[j:].any()


def test_every_changed_outcome_was_reissued():
    n = 0
    for c in N.check()['cases']:
        old = N._read(N.P.path(c['i']))['results'][0]
        r = N._read(N.path(c['i']))
        if old['legal'] != r['result']['legal']:
            assert r['result']['replayed'] and old['replayed']
            assert old['approach'][:r['fire']] == r['result']['approach'][:r['fire']]
            n += 1
    assert n == 5
