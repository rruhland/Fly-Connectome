import numpy as np
from scripts.continual import crossing_room as study, crossing_room_score as audit
from scripts.continual.real_envelope import response


def test_step_kernel_obeys_exchange_clock():
    for swap in (False,True):
        world = study.Account(study.old.rig_for('slow', False)[0], 73601, 'drop')
        angles, speeds = study.kernels(np.arange(14), world, swap)
        measured = response(np.ones((14,3)), study.GAIN, swap)
        np.testing.assert_allclose(angles, measured, atol=1.e-12)
        assert not speeds[0].any()
        assert abs(speeds[-1]).max()<1.e-12


def test_flex_kernel_matches_simulated_step():
    world = study.Account(study.old.rig_for('roll', True)[0], 73601, 'drop')
    world.flex.omega *= 1.27
    ages = np.r_[.96, 1.31 + np.arange(10)]
    for age in ages:
        flex = study.play.desk.optics.Flex(world.flex.omega, world.flex.decay)
        past = 0.
        prev = 0.
        for t in sorted({age, *(t for t in .96+np.arange(10) if t < age)}):
            x, v = study.kernels([t], world, True)
            q = x[0, 0]*study.LEVER[0]
            speed = 30*(q-prev)/(t-past)
            flex.advance((t-past)/30,speed)
            prev, past = q, t
        assert abs(v[0,0]-(speed*.35+flex.speed*.65))<1.e-12


def test_replay_and_shared_prefix():
    groups, _ = audit.load()
    row = next(r for r in study.play.read(study.old.ROOT/'part-0.json.gz') if r['role']=='early')
    with study.play.engine('crossing_room') as step:
        for role in study.ROLES:
            new = study.trial(row, role, step)
            assert new == groups[role][0]
