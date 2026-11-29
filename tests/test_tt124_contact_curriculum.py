from copy import copy

import mujoco
import numpy as np
import pytest

from scripts.experimental import tt124_contact_curriculum as curriculum


def test_collision_geometry_is_private_and_contact_extension_is_real():
    arena = curriculum.mpc.arena(width=32, height=32, detail='preview')
    try:
        model = arena.model
        blade = model.geom('learner_racket').id
        ball = model.geom('ball').id
        expanded = curriculum.bigger(model, blade, .026)
        assert model.geom_size[blade, 0] == .076
        assert expanded.geom_size[blade, 0] == pytest.approx(.102)
        np.testing.assert_array_equal(model.body_mass, expanded.body_mass)
        np.testing.assert_array_equal(model.body_inertia, expanded.body_inertia)
        np.testing.assert_array_equal(model.geom_contype, expanded.geom_contype)
        np.testing.assert_array_equal(model.geom_conaffinity, expanded.geom_conaffinity)
        np.testing.assert_array_equal(model.geom_size[np.arange(model.ngeom) != blade],
                                      expanded.geom_size[np.arange(model.ngeom) != blade])
        data = copy(arena.data)
        mujoco.mj_kinematics(model, data)
        center = data.geom_xpos[blade].copy()
        axes = data.geom_xmat[blade].reshape(3, 3).copy()
        fitted = center + .091 * axes[:, 0] + .0253 * axes[:, 2]
        data.qpos[arena._ball_joint:arena._ball_joint + 3] = fitted
        actual = mujoco.MjData(model)
        copydata = mujoco.MjData(expanded)
        for m, d in ((model, actual), (expanded, copydata)):
            mujoco.mj_copyData(d, m, data)
            mujoco.mj_forward(m, d)
        assert not any(set(c.geom) == {blade, ball} and c.efc_address >= 0 for c in actual.contact)
        assert any(set(c.geom) == {blade, ball} and c.efc_address >= 0 for c in copydata.contact)
        with pytest.raises(ValueError):
            curriculum.bigger(model, blade, .027)
    finally:
        arena.close()


def test_tangent_recenter_does_not_shift_the_plane_or_wrist():
    class Flat:
        @staticmethod
        def pose(_, *, jacobian):
            assert jacobian
            return None, None, np.eye(3, 5), np.zeros((3, 5))

    encounter = np.zeros(19)
    encounter[0] = .171
    encounter[1:4] = [.088, .019, .0]
    encounter[7:10] = [0., 1., 0.]
    path = np.zeros((curriculum.opt.H, 6))
    correction = curriculum.inside(Flat(), encounter, path, .076, 1.)
    assert 0.049 < correction[-1, 0] <= .05
    assert correction[0, 0] < correction[-1, 0]
    assert not correction[:, 1:].any()
    encounter[1] = 0.
    assert curriculum.inside(Flat(), encounter, path, .076, 1.) is None


def test_gate_credits_only_real_answers_and_retention():
    def case(old, c, d):
        def physical(outcome):
            if outcome is None:
                return None
            return dict(landed=outcome[0], answered=outcome[1], unmatched=outcome[2])
        return dict(stock=physical(old), status='attempted', arms={
            'curriculum': dict(physical=physical(c)), 'regulation': dict(physical=physical(d))})

    miss = (False, False, False)
    score = (True, True, False)
    unmatched = (True, True, True)
    no_reply = (True, False, False)
    rows = [case(miss, score, miss), case(miss, score, score), case(miss, unmatched, None),
            case(miss, no_reply, None), case(score, None, None)]
    receipt = curriculum.summarize(rows)
    assert receipt['totals']['curriculum']['rescued'] == 2
    assert receipt['curriculum_exclusive'] == 1 and receipt['advances']
    rows.append(case(score, miss, None))
    assert not curriculum.summarize(rows)['advances']


def test_saved_fork_protocol_and_paid_candidate_parity():
    assigned = curriculum.checked()
    assert {c['id'] for c in assigned['cases']}.isdisjoint(c['id'] for c in assigned['games'])
    result = curriculum._read(curriculum.OUT)
    assert result['complete']
    assert [r['case'] for r in result['rows']] == assigned['cases']
    for row in result['rows']:
        if row['status'] != 'attempted':
            assert not row['arms']
            continue
        direct, relaxed = [row['arms'][mode]['search'] for mode in curriculum.MODES]
        assert [p['goals_sha256'] for p in direct['levels'][:2]] == [p['goals_sha256'] for p in relaxed['levels'][:2]]
        for run in (direct, relaxed):
            assert [l['candidates'] for l in run['levels']] == assigned['candidates']
            assert run['final']['candidates'] == 9
            assert run['final']['refinement'] == 18
            if run['issued']:
                selection = run['decision']
                assert selection['legal'] and selection['robust'] >= 1
                assert run['levels'][selection['round']]['expansion_m'] == 0.
    assert result['summary'] == curriculum.summarize(result['rows'])
