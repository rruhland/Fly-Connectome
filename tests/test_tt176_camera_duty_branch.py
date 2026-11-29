"""Check the physical start gate before opening any camera or actor resource."""

from types import SimpleNamespace

import pytest

from scripts.experimental import tt176_camera_duty_branch as duty
from scripts.experimental.tt19_view_full_game import digest_json
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_initial_camera_gate_prevents_seventeenth_physical_launch():
    calls = []
    p = duty.camera_loop(lambda *a, **k: calls.append((a, k)), [16], 16, {})
    with pytest.raises(duty.StopBeforeSeventeenth):
        p()
    assert calls == []


def test_completed_camera_tape_failed_physical_advancement_and_cannot_restart(monkeypatch):
    outcomes = _read(duty.REPORT)
    camera = _read(duty.OUT)
    baseline = _read(duty.BASELINE)
    gate = _read(duty.GATE)
    assert len(camera['rows']) == len(baseline['rows']) == 16 and len(camera['cards']) == 96
    assert camera['cards'][:16] == baseline['cards']
    assert all(r['events'][-1]['kind'] == 'point' for r in camera['rows'])
    assert gate['candidate_prefix'] == digest_json(camera['rows'])
    assert gate['protocol'] == _hash(duty.PLAN) and gate['stable_sha256'] == _hash(duty.BASELINE)
    assert gate['checks'] == dict(own=True, median=False, tail=True, shared_or_record=False)
    assert not gate['advance']
    assert outcomes['shared_first_arrivals'] == dict(shared=16, rescues=0, losses=0)
    assert outcomes['initial_bank']['serial'] - outcomes['initial_bank']['initial_serial'] == 16
    monkeypatch.setattr(duty, 'read_plan', lambda feeds: (_read(duty.PLAN), dict(practice=camera['cards'])))
    monkeypatch.setattr(duty.LEARNER, 'evaluate', lambda *a, **k: pytest.fail('started a physical game after gate failure'))
    with pytest.raises(ValueError, match='promotion gate not met'):
        duty.run(SimpleNamespace(stage='finish', feeds=None))
