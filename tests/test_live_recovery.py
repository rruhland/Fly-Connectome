import numpy as np
from scripts.continual import live_recovery as j,live_recovery_score as s


def test_departure_is_required_and_stroke_has_priority():
    class Fake:
        tick = 1
        windows = []
        def command(self,*_):
            self.tick += 1
            return np.ones(6)*.3
    p = j.player(Fake)()
    def act():
        return p.command(None,None,np.zeros(6),np.ones(6),None,None)
    np.testing.assert_array_equal(act(),.3)
    p.windows.append(dict(t=2))
    np.testing.assert_array_equal(act(),.3)
    p.windows[0]['outgoing'] = [[3,None]]
    np.testing.assert_allclose(act(),np.r_[np.clip(j.GOAL,-.8,.8),0.])
    p.windows.append(dict(t=4))
    np.testing.assert_array_equal(act(),.3)
    assert len(p.windows[0]['recovery_ref'])==1


def test_paired_games():
    d = j._read(j.ROOT/'results.json')
    assert d==s.report()
    assert d['criteria']==dict(gained=0,lost=6,deep_lost=5,positive=0,passed=False)
    assert d['panels']['prepared']['replies']==[13,13]
    assert d['commands']==973 and d['controls']==1256
