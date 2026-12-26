import numpy as np
from scripts.continual import turn_travel as travel


def test_command_turn_wait_and_recross():
    u = np.zeros((9,3))
    u[:,0] = [0,1,1,1,1,.99,.2,.22,1]
    assert list(travel.windows(u))==[(2,'hold',0),(6,'turn',1),(8,'turn',-1)]


def test_forecasts_ignore_all_later_reads_and_commands():
    rng = np.random.default_rng(1240)
    u,q = rng.normal(size=(2,17,3))
    q[0] = 0.
    def replay(a,b):
        model = travel.Model()
        model.follow(u,q)
        return model.follow(a,b)
    base = replay(u,q)
    for h in range(1,4):
        a,b = u.copy(),q.copy()
        a[6+h:] = 100
        b[7:] = -100
        perturbed = replay(a,b)
        for name,values in base.items():
            np.testing.assert_array_equal(values[h-1][:7],perturbed[name][h-1][:7])


def test_full_response_matches_profile():
    rng = np.random.default_rng(1241)
    u,q = rng.normal(size=(2,30,3))
    q[0] = 0.
    u[:3] = 0.
    tape = list(zip(range(len(q)),u.tolist(),q.tolist()))
    model = travel.Model()
    first = model.follow(u,q)
    for bank in first.values():
        for a,b in zip(bank,first['frozen'],strict=True):
            np.testing.assert_array_equal(a,b)
    for m,t in [(model.first,tape[:9]),(model.full,tape)]:
        profile = travel.arm.Profile()
        profile.follow(t)
        np.testing.assert_allclose(m.w,profile.model.w,atol=1.e-10)
        np.testing.assert_allclose(m.p,profile.model.p,atol=1.e-10)
