from types import SimpleNamespace
import numpy as np
import pytest
from scripts.continual import table_surface_score as score,table_surface as motor


def test_zero_change_and_mirrored_shifts():
    player = motor.motor.Motor(False)
    for _,_,g in score.job.capture.games(set()):
        for p in g['points']:
            if len(p['windows'])<2:
                continue
            _,h = score.job.cap.index(p,1)
            u,j,f = player.choose(h['x'],h['q'],h['ref'])
            a,b,c,d = motor.action(player,h,0.)
            np.testing.assert_array_equal(a,u)
            np.testing.assert_array_equal(c,f)
            assert j==b and d[5]>0 and d[1]>0
            assert np.count_nonzero(d)==2
            m = motor.action(player,h,-.15)
            n = motor.action(player,h,.15)
            np.testing.assert_allclose(m[2]+n[2],2*f,rtol=0,atol=1.e-12)
            assert max(abs(m[0]).max(),abs(n[0]).max())<=.8
            return
    pytest.fail('No paired launch')


def test_surface_restoration_on_exit():
    def fake():
        g = SimpleNamespace(solref=np.array([-100000.,-24.]))
        return SimpleNamespace(model=SimpleNamespace(geom=lambda _:g),table_panels=('table',))
    a,b = fake(),fake()
    with pytest.raises(RuntimeError):
        with score.job.surface(a,b,65.):
            for obj in (a,b):
                assert obj.model.geom('table').solref[1]==-65.
            raise RuntimeError('stop')
    for obj in (a,b):
        assert obj.model.geom('table').solref[1]==-24.


def test_native_rebound_comparisons():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    for condition in r['results'].values():
        x = condition['combined']
        assert x['n']==85
        assert x['legal'][0]==57-x['lost_nominal']+x['added_nominal']
        if 'ceiling' in x:
            assert x['ceiling']==x['legal'][0]+x['rescued']==x['legal'][1]+x['displaced']


def test_full_reissue_and_phase_screen():
    from scripts.continual import surface_witness_score as witness
    r = witness.report()
    assert r==witness._read(witness.ROOT/'results.json')
    assert r['n']==r['agreement']==8
    assert r['legal']+sum(r['faults'].values())==r['n']
    assert r['optical']<=r['n']
    for x,y,z in r['ratios'].values():
        assert 0<x<y<z
