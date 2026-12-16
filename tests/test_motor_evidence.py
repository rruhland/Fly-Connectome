import numpy as np
from scripts.continual import motor_evidence as policy


def test_identity_and_no_change_produce_no_evidence():
    assert policy.probability(0.)==.5
    a = policy.Evidence((policy.policy.forward.Motion(),None))
    assert a.weight()==.5
    assert policy.probability(-1)<a.weight()<policy.probability(1)


def test_reproduce_observed_inputs():
    d = policy.report()
    r = policy._read(policy.ROOT/'results.json')
    for a in (d,r):
        assert a.pop('cpu')>0
    assert d==r
