"""CL1876. Use the matched unrounded paths and distinguish action from motion."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import active_velocity as audit


def test_signed_velocity_and_subcount_changes():
    path = np.array([[0., .25, .5]])
    control = -path
    np.testing.assert_array_equal(audit.velocity(path, control), [[audit.SCALE/2]*2])
    np.testing.assert_array_equal(audit.velocity(path+1., path), [[0., 0.]])


def example():
    return dict(group=0, slot=0, schedule="AABBAA", body="A", key="a", preceding="b",
                law={"lag": [2]}, delay=0, prefix=[[2]], target=[[1], [2]], load=[0],
                u=[[[1]]], actual=[[[1.25]], [[1.75]]], q=[[[1]], [[2]]])


def test_raw_unloaded_target_preserves_fractional_position():
    reference = example()
    row = deepcopy(reference)
    row["load"] = [-2]
    row["actual"][-1] = [[-.25]]
    row["q"][-1] = [[0]]
    actual, _, _, target = audit.paired([row], [reference], 0)
    np.testing.assert_array_equal(target[0, :, 0, 0], [1.25, 1.75])
    assert audit.velocity(actual, target).item() == 2*audit.SCALE


@pytest.mark.parametrize("field,value", [("delay", 2), ("load", [1]), ("u", [[[2]]]),
                                         ("q", [[[1]], [[1]]]), ("actual", [[[1.]], [[1.75]]])])
def test_mismatched_reference_refused(field, value):
    with pytest.raises((AssertionError, ValueError)):
        audit.paired([example()], [dict(example(), **{field: value})], 0)


def test_issued_changes_can_precede_and_outlast_visible_differences():
    u = np.zeros((1, 4, 2, 1))
    u[0, 0, 1] = 1.
    y = np.zeros((1, 5, 2, 1))
    y[0, 2:4, 1, 0] = (.3, .55)
    q = np.floor(y+.5)
    t = audit.timing(u, y, q, 0, 1, reads=(1, 2, 3, 4))
    assert t["1"]["command"]["at"] == 1 and t["1"]["continuous"]["by"] == 0
    assert t["2"]["continuous"]["at"] == 1 and t["2"]["encoder"]["by"] == 0
    assert t["3"]["encoder"]["at"] == 1
    assert t["4"]["encoder"] == dict(at=0, by=1)
    with pytest.raises(ValueError):
        audit.timing(0.*u, y, q, 0, 1, reads=(4,))


def test_omit_whole_history_and_allow_ties():
    c = audit.compare(np.array([3., 2., -1., 1.e-9]), np.array([1, 1, 2, 2]))
    assert c["gains"] == 2 and c["losses"] == 1
    assert c["min_omit"] == pytest.approx(-.5) and c["max_omit"] == 2.5


def test_recompute_archive_from_pinned_inputs():
    result = audit.audit()
    assert result == json.loads((audit.ROOT/"results.json").read_bytes())
    c = result["combined"]
    assert c["first"]["full_vs"]["frozen"]["losses"] == 24
    assert c["all"]["full_vs"]["raw"]["losses"] == 138
    t = c["switch"]["differences"]["frozen"]["3"]
    assert t["command"]["by"] == 17 and t["continuous"]["by"] == 0
