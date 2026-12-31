import numpy as np
import pytest

from scripts.continual import surface_return44 as update
from scripts.continual import surface_return44_play as study


def test_all_ordered_pairs_and_blind_reset():
    setups = {study.names(i) for i in range(study.N)}
    assert len(setups)==12 and all(x!=y for x,y in setups)
    models = study.actors()
    for a in models.values():
        np.testing.assert_array_equal(a.weights(), models["ordinary"].weights())
        a.observe(None)
        assert a.summary()==models["ordinary"].summary()


def test_memory_changes_before_next_offer_only():
    models = study.actors()
    prior = models["frozen"].summary()
    reading = {"arcs":[[1.93, .55, .95, 0., 0., 0.], [0.]*6, [0.]*6],
               "old":None, "lag":None, "observations":20}
    for a in models.values():
        a.observe(reading)
    assert models["recall"].estimate().level<update.old.BASE
    assert models["frozen"].summary()==prior
    assert models["ordinary"].updated==1
    assert not np.array_equal(models["recall"].weights(), models["frozen"].weights())
    assert np.array_equal(models["recall"].weights(), models["forget"].weights())
    with pytest.raises(ValueError):
        update.Player(models["ordinary"],"unknown")


def test_writes_do_not_substitute_body_or_trust():
    models = study.actors()
    for k in range(6):
        r = dict(arcs=[[1.86, .74 if k<3 else .55, .83, 0., 0., 0.],[0.]*6,[0.]*6],
                 old=None,lag=(.2,.4,.1),observations=19)
        for a in models.values():
            a.observe(r)
    a,b = [models[m].estimate() for m in ("ordinary","recall")]
    assert a.level!=b.level and a.timing==b.timing and a.slope==b.slope and a.trust==b.trust
    assert models["recall"].estimate().level != models["forget"].estimate().level


def test_only_law_is_substituted():
    i = 7
    p, _ = study.scenario(i,"desk")
    original = study.trial.launches(i+study.SEED,study.T,"desk")
    mask = np.ones(p.shape[1],bool)
    mask[[109,142,143]] = False
    np.testing.assert_array_equal(original[:,mask],p[:,mask])
    assert np.array_equal(original[:4], p[:4]) and np.array_equal(original[8:],p[8:])
    assert not np.array_equal(original[4:8],p[4:8])
