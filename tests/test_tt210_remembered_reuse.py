import numpy as np
from scripts.experimental.tt210_remember_successful_reuse import select_old


def test_only_forgotten_locally_confirmed_program_can_return():
    a = np.array([0.0, 0.0])
    b = np.array([0.5, 0.2])
    history = [("current", a, True), ("old", b, True), ("far", a + 3, True)]
    assert select_old(a, history, {"old", "far"}) == "old"
    assert select_old(a, history + [("old", a, False)], {"old", "far"}) is None
    assert select_old(a, history, {"never-used"}) is None
