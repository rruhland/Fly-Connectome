from copy import copy
import numpy as np
from scripts.continual import blade_sessions_score as s


def test_new_mechanics_and_carry_have_distinct_state():
    for key in s.run.TOOLS:
        original = s.run.Response(key)
        oracle = s.blades.Tool(key)
        seq = [0.,.14,.13,-.005,-.7,.2,0.]
        np.testing.assert_allclose([.65*original.advance(.01,v) for v in seq],
                                   [oracle.advance(.01,v) for v in seq])
        clone = copy(original)
        clone.omega *= .9
        np.testing.assert_allclose(original.advance(.01,.6)*.65,oracle.advance(.01,.6))
        if key!='rigid':
            assert original.omega!=clone.omega


def test_recompute_held_decisions_and_later_play():
    d = s.load(s.ROOT/'results.json',set())
    for g,start in enumerate(d['starts']):
        rows = s.sim.play.read(s.run.path(g))
        assert s.startup(rows)==start
        assert all(r['role']=='nearest' and r['level'] for r in rows[:10])
        assert all(r['prefix']['origin']==r['prefix']['prep'][-1]['issued'] for r in rows)
    fresh = s.score.contrast(d['groups'],d['waits'],d['holds'],s.ROLES)
    for key in ('motion','parts','prep','settle'):
        assert fresh[key]==d[key]
    assert d['diagnostic']==s.control.summary(d['data'])
    assert not d['checks']['shadow']['preparation']
