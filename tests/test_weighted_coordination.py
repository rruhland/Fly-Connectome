import numpy as np
from scripts.continual import weighted_coordination as learner,weighted_coordination_trials as job


def test_model_continues_to_learn_even_at_small_weight():
    m = learner.Map('carry',(learner.forward.Motion(),None))
    m.compare.total = -5
    m.memory.mean[1] = .2
    before = m.read()[0,1]
    assert 0<before<.01
    m.compare.total = 5
    assert m.read()[0,1]>.19


def test_reissue_all_weights_and_paired_controls():
    assert job.report()==job._read(job.ROOT/'results.json')
