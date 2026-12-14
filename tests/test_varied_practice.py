import json
import numpy as np

from scripts.continual import varied_practice as v, varied_report as audit


def test_all_awards_and_histories():
    assert json.loads(json.dumps(audit.report())) == json.loads((v.ROOT/'results.json').read_text())


def test_tied_fault_grade_and_legal_priority():
    grade = np.zeros((8, 3))
    grade[0] = 5.
    bits = np.zeros((8, 3), bool)
    assert v.order(bits, grade, True)[0] == 0
    assert v.order(bits, grade, False)[0] == 1
    bits[-1, 1:] = True
    bits[-2, :2] = True
    for tie in (True, False):
        assert v.order(bits, grade, tie)[:2].tolist() == [6, 7]


def test_no_shared_launch_or_stress_label_used_for_choice():
    ids = np.arange(v.N)
    ids[1] = 0
    mask = audit.eligible(ids)
    assert not mask[:2, 1:3].any()
    table = np.zeros((v.N, v.N+1, 3), bool)
    table[:2, 1:3] = True
    table[:, 4, 2] = True
    assert audit.fixed(table, mask) == 0
    table[2, 2, :2] = True
    assert audit.fixed(table, mask) == 2


def test_training_uses_equal_simulation_budget_and_no_grade_heights():
    seen = []
    def toy(delta, dz):
        seen.extend([dz]*len(delta))
        return np.zeros(len(delta), bool), np.ones(len(delta))
    def evaluate(delta):
        return tuple(np.stack(s, axis=1) for s in zip(*(toy(delta, z) for z in v.HEIGHTS[:3])))
    v.practice(1, evaluate, False)
    assert len(seen) == 96 and set(seen) == {0., .001, -.001}
    assert v.archive()['curves'].shape == (14, 4, 2, 24)
