import json

import numpy as np
import pytest

from scripts.continual import static_ambiguity as study


def test_camera_motion_preserves_rotated_tool_but_changes_fixed_landmark():
    from scripts.continual.unseen_mount import rotation

    rig = study.optics.Rig()
    rest = study.optics.Frame(None, np.zeros(3), np.eye(3))
    turn = rotation(4.)
    tool = np.array([[0., .076, .006], [0., -.065, 0.], [.076, 0., .006]])
    before = tool @ rotation(-2.).T
    after = tool @ rotation(2.).T
    for fixed in (rig.table(), rig.wrist(rest)):
        moved = study.rotate_lens(fixed, turn)
        np.testing.assert_allclose(fixed.project(before), moved.project(after), atol=1.e-10, rtol=0)
        assert not np.allclose(fixed.project(before), fixed.project(after))
        landmark = np.array([0., .05, .04])
        assert not np.allclose(fixed.project(landmark), moved.project(landmark))


def test_render_and_reject_one_changed_wrist_pixel():
    cv2 = pytest.importorskip("cv2")
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        frames = {key: study.render(*case) for key, case in study.CASES.items()}
        rows = study.compare(frames)
        assert study.grade(rows) == dict(passed=True, equal_prior_minimum_mae_deg=2.,
                                         equal_prior_maximum_within_one_degree=.5)
        assert all(r["sha256"]["tool_only"] == r["sha256"]["cameras_only"] for r in rows)
        frames["cameras_only"]["wrist"][3][17, 7, 1] ^= 1
        assert study.grade(study.compare(frames)) == {"passed": False}
    finally:
        cv2.setNumThreads(threads)


def test_require_all_frames_and_a_visible_change():
    data = json.loads((study.ROOT / "results.json").read_text())
    rows = data["frames"]
    assert len(rows) == 10
    assert data["tool_and_camera_degrees"] == {k: list(v) for k, v in study.CASES.items()}
    assert study.grade(rows)["passed"] and data["passed"]
    assert not study.grade(rows[:-1])["passed"]
    rows[0]["pixels_different_from_tool_only"]["reference"] = 0
    assert not study.grade(rows)["passed"]
