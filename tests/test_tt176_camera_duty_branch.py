"""Check the physical start gate before opening any camera or actor resource."""

import pytest

from scripts.experimental.tt176_camera_duty_branch import StopBeforeSeventeenth, camera_loop


def test_initial_camera_gate_prevents_seventeenth_physical_launch():
    calls = []
    p = camera_loop(lambda *a, **k: calls.append((a, k)), [16], 16, {})
    with pytest.raises(StopBeforeSeventeenth):
        p()
    assert calls == []
