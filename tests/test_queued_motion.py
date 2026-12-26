"""Causal accounting, numerical updates and independent result checks for CL1475."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import queued_motion as m, queued_motion_trials as trials


def rig():
    return np.tile([[.1], [-1.], [1.]], (1, 5))


def test_batch_matches_completed_read_updates():
    rng = np.random.default_rng(1475)
    q, ref = rng.normal(size=(2, 31, 5))
    scale = np.arange(1., 6.)
    batch, stream = m.Response(), m.Response()
    batch.fit(q, ref, scale)
    for i in range(1, len(q)-1):
        stream.update((ref[i]-q[i])/scale, (q[i]-q[i-1])/scale,
                      (ref[i+1]-ref[i])/scale, (q[i+1]-q[i])/scale)
    assert stream.n == batch.n == 29
    np.testing.assert_allclose(batch.weights(), stream.weights(), atol=1.e-13)
    np.testing.assert_allclose(batch.prior(1).weights(), np.roll(batch.prior().weights(), 1, axis=1))
    assert batch.prior().n == 0


def test_pending_features_use_order_and_pre_write_readings():
    # q1 = .25, q2 = .25+.5*(1-.25)+.2*.25+.25*(.5-1)
    z = np.zeros(5)
    queue = [np.ones(5), .5*np.ones(5)]
    w = m.Response().weights()
    actual = m.landing(w,z,z,z,queue)
    np.testing.assert_allclose(actual,.55)
    assert np.all(actual != m.landing(w,z,z,z,queue[::-1]))
    np.testing.assert_array_equal(m.landing(w,z,z,z,[]),z)


@pytest.mark.parametrize('delay', [0,1,2,3])
def test_reference_catch_up_at_first_feasible_exchange(delay):
    ref = np.zeros(5)
    rates = np.full((8,5), .15)
    policy = trials.Policy('catch', delay, None, rig(), 12., ref, rates)
    applied = []
    for t in range(8):
        action = policy(t, ref, ref)
        ref = ref+.1*action
        applied.append(action)
    np.testing.assert_allclose(np.array(applied[:delay]),0.)
    np.testing.assert_allclose(applied[delay],.15*(1+delay))
    np.testing.assert_allclose(ref,.12)


def test_pending_update_does_not_learn_unreceived_writes():
    limits = rig()
    start = np.full(5, .99)
    active, frozen = m.Response(), m.Response()
    policies = [trials.Policy(r, 2, model, limits, 20., start, np.full((12,5), .8))
                for r, model in (('online',active),('frozen',frozen))]
    for t in range(3):
        for p in policies:
            p(t, start, start)
            assert all(np.max(abs(x)) <= 1. for _,x in p.pending)
            assert np.max(abs(p.issued[-1])) <= .8
        assert active.n == t and frozen.n == 0
        # No movement in the held prefix. The first nonzero write has not been read back.
        np.testing.assert_array_equal(active.gram,frozen.gram)
        np.testing.assert_array_equal(active.rhs,frozen.rhs)
    for p in policies:
        p(3,np.full(5,.993),np.ones(5))
    assert active.n == 3 and frozen.n == 0
    assert np.any(active.gram != frozen.gram)


def test_current_decision_is_independent_of_future_revisions():
    desired = m.references(np.zeros(5),np.full((12,5),.3),rig())
    revised = desired.copy()
    revised[4:] = -1.
    queue = [np.zeros(5),np.zeros(5)]
    def read(x):
        actor = m.Feedback(m.Response(),rig(),10.)
        return actor.issue(0,np.zeros(5),np.zeros(5),queue,x)
    np.testing.assert_array_equal(read(desired),read(revised))


def test_protocol_and_paired_outcomes():
    trials.check_pins()
    data = json.loads((trials.ROOT/'results.json').read_text())
    for path, digest in data['pins'].items():
        assert trials.digest(Path(path)) == digest
    for delay, roles in trials.ROLES.items():
        rows = data['rows'][str(delay)]
        assert [(r['game'],r['leg']) for r in rows] == sorted((r['game'],r['leg']) for r in rows)
        assert len(rows) == (93 if delay == 2 else 24)
        assert all(set(r['arms']) == set(roles) for r in rows)
        summary = trials.report(rows, roles)
        assert summary == data['summary'][str(delay)]
        for role in roles:
            for other,contrast in summary[role]['against'].items():
                assert contrast['net'] == len(contrast['saved'])-len(contrast['lost'])
                assert contrast['net'] == summary[role]['legal']-summary[other]['legal']
                assert contrast['trimmed'] <= contrast['net']


def test_reference_audit_is_reproducible_without_simulator():
    from scripts.continual import queued_motion_audit as check
    data = json.loads((trials.ROOT/'results.json').read_text())
    audit, _ = check.audit(data)
    assert data['reference_audit'] == audit
    assert len(audit) == 93
    assert all(r['restored'] < r['deadline'] for r in audit)
    assert sum(r['lost'] for r in audit) == 9
