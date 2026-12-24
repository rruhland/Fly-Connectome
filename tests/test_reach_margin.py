import numpy as np

from scripts.continual import reach_margin as reach


def test_reach_bound_with_random_joint_angles_and_disk_points():
    from scripts.experimental import tt1065_rotary_transfer as body
    rng = np.random.default_rng(938)
    arm, shift = body.Arm(), reach.engine.load_shift()
    q = rng.uniform(-3., 3., (10000, 5))
    pose = arm.pose(q)
    normal = pose[:, 3:]
    tangent = np.cross(rng.normal(size=normal.shape), normal)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    radius = rng.uniform(0., .076, len(q))
    x = pose[:, :3]+shift+tangent*radius[:, None]+rng.uniform(-.026, .026, (len(q), 1))*normal
    assert (reach.lower_bound(arm, shift, x) <= radius+1.e-10).all()


def test_same_ball_before_recorded_touches():
    d = reach.load(reach.ROOT/'results.json', set())
    for k, v in reach.grade(d['rows']).items():
        assert v == d[k]
    assert d['comparisons'] == 202 and d['max_error'] < 1.e-9
    assert d['high']['n'] == 7 and d['violations'] == 0
    assert d['wins']['n'] == 109 and d['faults']['n'] == 14
