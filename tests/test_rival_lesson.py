import json

import numpy as np
import pytest

from scripts.continual import rival_lesson_score as report
from scripts.continual.rival_lesson_score import model, trial, ROOT


def corpus(name="earlier"):
    return trial.match.env.read(ROOT/f"pilot-{name}.json.gz")["rows"]


def test_pass_is_measured_with_no_outward_signal_and_held_after_departure():
    class Arm:
        def pose(self,q):
            return np.array([[0.,-1.40,1.,0.,1.,0.]])
    eye = model.Sight(Arm(), np.zeros(3), -1.)
    for packet in (None, [0.]*5, [0.,-1.,1.,0.,-3.,0.], [np.nan]*6):
        eye.see(packet, np.zeros(5))
    assert eye.value is None
    eye.see([.04,-1.38,.98,0.,-3.,0.], np.zeros(5))
    np.testing.assert_allclose(eye.value, [-.04,-.02])
    assert eye.departure is None
    eye.see([.03,-1.38,.99,0.,3.,0.], np.zeros(5))
    eye.see([0.,-1.4,1.,0.,-1.,0.], np.zeros(5))
    np.testing.assert_allclose(eye.value, [-.04,-.02])
    np.testing.assert_array_equal(eye.departure, [0.,3.,0.])


def test_memory_affects_only_later_nearby_inputs():
    x = np.ones(6)
    earlier = model.Memory("carry")
    frozen = model.Memory("frozen")
    opposite = model.Memory("opposite")
    for m in (earlier,frozen,opposite):
        m.update(x, np.zeros(2), None)
        assert not m.entries
        np.testing.assert_array_equal(m.read(x), np.zeros(2))
        m.update(x, np.zeros(2), np.array([.04,-.04]))
    assert not frozen.read(x).any()
    assert earlier.read(x)[0] > opposite.read(x)[0] > 0.
    assert earlier.read(x)[1] < opposite.read(x)[1] < 0.
    with pytest.raises(ValueError):
        model.Memory("unsupported")


@pytest.mark.parametrize("name", ["earlier","next"])
def test_decisions_precede_their_own_observations_and_omit_current_panel(name):
    files = set()
    patch = trial.acquire(name,files)
    assert ROOT/f"fit-{name}.json.gz" not in files
    assert len(patch.centers)==(48 if name=="next" else 50)
    memory = model.Memory("carry")
    for r in corpus(name):
        x = model.key(r["f"])
        first = np.array(r["estimates"]["frozen"])
        expected = first + memory.read(x)
        np.testing.assert_allclose(expected, r["estimates"]["carry"], atol=1.e-13)
        actual = patch.read(x,expected)
        np.testing.assert_allclose(actual,r["actions"]["carry"],atol=1.e-11)
        assert abs(actual).max() <= 3.60000001 and np.linalg.norm(actual) <= 5.00000001
        value = r["observed"]["near"]
        memory.update(x, first, None if value is None else np.array(value))


def test_regrade_preserves_every_changed_result():
    rows = corpus()+corpus("next")
    expected = report.summary(rows)
    assert expected == json.loads(report.REPORT.read_bytes())["combined"]
    assert expected["n"] == 98
    entry = expected["choices"]["carry"]
    assert entry["nominal"]["n"] == 84 and entry["stable"]["n"] == 80
    assert len(entry["nominal"]["gained"]) == len(entry["nominal"]["lost"]) == 1
    assert entry["distance"] < expected["choices"]["stock"]["distance"]
