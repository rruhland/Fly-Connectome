import numpy as np

from scripts.experimental import tt1525_low_contact_reach as reach


def test_inverse_preserves_requested_face_direction_and_front_depth():
    arm = reach.rotary.Arm()
    pitch, yaw = np.radians([35., -9.])
    p = np.array([.85, -1.69, -1.6, pitch, yaw])
    q = reach.pose(arm, p)
    center, normal = reach.frame(arm, q)
    expected = [np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch), np.sin(pitch)]
    np.testing.assert_allclose(normal[0], expected, atol=1.e-10)
    gap, _ = reach.distances(arm, p, center[0] + reach.FRONT*normal[0], .060)
    np.testing.assert_allclose(gap, 0., atol=1.e-10)


def test_reference_box_clips_to_rails_without_coupling_joints():
    q = np.r_[reach.LIMITS[0, :2], reach.LIMITS[1, 2:4], 0.]
    lower, upper = reach.reference_box(q, 2)
    np.testing.assert_allclose(lower[:2], q[:2])
    np.testing.assert_allclose(upper[2:4], q[2:4])
    np.testing.assert_allclose(upper[:2] - lower[:2], 2*reach.STRIDE[:2])
    np.testing.assert_allclose(upper[-1] - lower[-1], 4*reach.STRIDE[-1])


def test_receipts_cover_all_wings_and_store_constrained_pose_witnesses():
    receipt = reach._read(reach.ROOT / 'summary.json')
    rows = receipt['rows']
    assert len(rows) == len({r['prefix'] for r in rows}) == 72
    assert sum(r['paid'] for r in rows) == 24
    assert sum(not r['touch'] for r in rows) == 4
    for row in rows:
        for sample in row['candidates']:
            q = np.array([p for p in sample['pose'] if p is not None])
            assert np.all(q >= reach.LIMITS[0] - 1.e-5)
            assert np.all(q <= reach.LIMITS[1] + 1.e-5)
