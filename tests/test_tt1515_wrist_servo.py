import numpy as np

from scripts.experimental import tt1515_wrist_servo as pilot


def test_cross_axis_encoder_correction_and_limits():
    limits = np.array([[.086]*6, [-2.]*6, [2.]*6])
    x = np.array([-.20, -.53, .85, -.5, -5., -2.])
    coef = pilot.R.Arm().coef
    params = [24., 0., 0., 0.]
    d, k = pilot.program(x, limits, coef, params)
    static, fixed = pilot.program(x, limits, coef, params, False)
    ref = static[0, 0]*limits[0, :5]
    q = ref.copy()
    q[:3] += [.02, .01, .005]
    prev = q.copy()
    prev[:3] -= [.005, .002, .0005]
    u = pilot.action(d[0, 0], k, q, prev, ref)
    expected = [0., 0., 0., -.8*.02/.086, -.7*.03/.086, 0.]
    np.testing.assert_allclose(u, expected, atol=1.e-12)
    np.testing.assert_allclose(pilot.action(static[0, 0], fixed, q, prev, ref), 0., atol=1.e-12)
    assert abs(pilot.action(d[0, 0], k, q, prev, ref+1)).max() == .8


def test_both_launch_and_release_are_excluded():
    def example(launch, release, award):
        return dict(launch=launch, release=release, legal=[award, award[::-1]], hit=[[True]*2]*2)
    held = example(1, 'a', [True, False])
    rows = [held, example(1, 'b', [True, False]), example(2, 'a', [True, False]),
            example(2, 'b', [False, True])]
    assert pilot.choose(rows, held) == [1, 0]


def test_complete_paired_receipts():
    result = pilot._read(pilot.ROOT/'summary.json')
    rows = result['rows']
    assert len({r['prefix'] for r in rows}) == len(rows) == 72
    assert pilot._hash(pilot.PLAN) == result['protocol']
    assert result['stats']['legal'][0] == 24
    assert pilot.evaluate(rows) == result['stats']


def test_command_and_protection_checks():
    check = pilot._read(pilot.ROOT/'reissue.json')
    source = pilot.ROOT/'summary.json'
    assert check['source'] == pilot._hash(source)
    assert check['cuts'] == 72 and check['commands'] > 72*10 and check['max_error'] < 1.e-9
    gate = pilot._read(pilot.ROOT/'retention.json')
    assert gate['pins'][str(source)] == check['source']
    rows = pilot._read(source)['rows']
    y = np.array([r['chosen_legal'][:3] for r in rows])
    keep = np.array(gate['votes']) >= 3
    assert (~keep).sum() == gate['changed']
    v = np.where(keep[:, None], y[:, :1], y)
    assert v.sum(0).tolist() == gate['legal']
    assert (~v & y[:, :1]).sum(0).tolist() == gate['lost']
