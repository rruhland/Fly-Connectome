from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.donor_score import Comparison
from scripts.bouncing.donor_audit import check
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_donor import Donor


def make(memory=None,broken=False):
    model = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(np.eye(8),(8,1,1)),rhs=np.zeros((8,8)),
                            coefficient=lambda h:np.zeros(6))
    return Competitive(SimpleNamespace(model=model),memory,broken=broken)


def feed(learner,seed):
    rng = np.random.default_rng(seed)
    ref = np.zeros(5)
    for i in range(7):
        learner.observe(2*i,ref+.002*rng.normal(size=5),ref,valid=np.arange(5)!=i)
        ref = ref+.01*rng.normal(size=5)
        learner.acknowledge(ref)
    learner.reset()


def test_only_completed_intervals_cross_attempts():
    donor = Donor()
    prior = None
    for seed in (1,2):
        learner = make(prior)
        finish = donor.watch(learner,make)
        feed(learner,seed)
        finish()
        actual = learner.export()
        alternatives = donor.alternatives(actual)
        single = make()
        feed(single,seed)
        np.testing.assert_array_equal(alternatives["single"].rhs,single.model.rhs)
        np.testing.assert_array_equal(alternatives["single"].evidence,single.evidence)
        assert alternatives["older"].updates+single.model.n==actual.updates
        rotated = alternatives["rotated"]
        assert not np.array_equal(rotated.rhs,actual.rhs)
        np.testing.assert_array_equal(rotated.gram,actual.gram)
        np.testing.assert_array_equal(rotated.evidence,actual.evidence)
        assert not alternatives["unscored"].count.any()
        assert actual.count.any() and not make(rotated).broken
        prior = actual
    # A missed release keeps the last informative encounter available.
    donor.watch(make(prior),make)()
    assert donor.alternatives(prior)["single"] is alternatives["single"]
    with pytest.raises(ValueError,match="Missing matched"):
        Donor().alternatives(prior)


def test_previous_draw_is_shared_before_any_role_observes():
    c = Comparison("controls")
    memory = dict(prior="truth",new_motor="discard",relative="discard",
                  new_window="discard",new_pitch="discard",restart="discard")
    weights = dict(prior=.75)
    c.previous["prior"] = np.ones((60,3))
    c.history(memory,weights)
    c.previous["prior"] = np.zeros((60,3))
    memory["prior"] = "next"
    assert memory["restart"]==memory["new_pitch"]==memory["new_window"]=="truth"
    assert memory["new_motor"] is memory["relative"] is None
    assert weights["relative"]==weights["new_pitch"]==weights["restart"]==0.
    assert weights["frozen"]==weights["new_motor"]==.75
    assert c.previous["new_window"] is c.previous["restart"] is None
    assert c.previous["new_motor"].all() and c.previous["frozen"].all()


def test_checkpoint_starts_are_independent():
    learner = make()
    feed(learner,7)
    stored = learner.export()
    with pytest.raises(ValueError):
        Comparison("archive")
    c = Comparison("loaded",stored=stored)
    memory,weights = {},{}
    for i in range(2):
        c.previous["prior"] = "discard"
        c.history(memory,weights)
        assert not c.previous and not any(weights.values())
        assert memory["relative"] is None and memory["prior"] is stored
        assert not memory["unscored"].evidence.any()
        learner = make(memory["prior"])
        feed(learner,i)
        memory["prior"] = learner.export()
        weights["prior"] = 1.
        assert stored.updates<memory["prior"].updates


def test_reject_leaked_or_incomplete_motor_history():
    empty = dict(inherited=0,weight=0.,response_prior=False)
    start = dict(prior=dict(empty,updates=15),relative=empty)
    later = dict(prior=dict(empty,inherited=15,updates=20),relative=empty,
                 older=dict(empty,inherited=8),single=dict(empty,inherited=7))
    panel = dict(study="credit",cases=dict(a=dict(rows=[start]),b=dict(rows=[later])))
    check(panel)
    later["single"]["inherited"] = 8
    with pytest.raises(ValueError,match="Wrong inverse"):
        check(panel)
    later["single"]["inherited"] = 7
    later["relative"] = dict(empty,response_prior=True)
    with pytest.raises(ValueError,match="Wrong response"):
        check(panel)
