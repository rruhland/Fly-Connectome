import json
import subprocess
from types import SimpleNamespace

import numpy as np

from scripts.continual import desk_cameras as optics, wrist_evidence as study


def test_horizontal_bearing_only_and_restore():
    rig, sensor = optics.Rig(), optics.Sensor()
    prior = SimpleNamespace(rig_for=lambda *args: (rig, sensor))
    frame = optics.Frame(None, np.array([.014, .022, .025]), np.eye(3), flex=.003)
    before = rig.wrist(frame)
    target = before.eye+.24*before.axes[2]
    with study.stress(prior, 8):
        changed, same = prior.rig_for('roll', True)
        assert same is sensor
        after = changed.wrist(frame)
        np.testing.assert_allclose(after.eye, before.eye)
        np.testing.assert_allclose(after.axes@after.axes.T, np.eye(3), atol=1.e-12)
        np.testing.assert_allclose(after.axes[1], before.axes[1])
        np.testing.assert_allclose(changed.table().axes, rig.table().axes)
        np.testing.assert_allclose(changed.face(frame), rig.face(frame))
        assert after.project(target)[0] < 239.5
    assert prior.rig_for('roll', True)[0] is rig
    assert study.shifted(rig, 0.) is rig


def test_held_and_absence():
    held = [[255., 90., 12.], None, [256., 90., 12.], [254., 90., 12.]]
    latest = dict(ball=[251., 112., 20.])
    assert study.offset(held, latest) == 11.5
    assert study.offset(held, latest, True) == -4.
    assert study.offset(held[:3], latest, True) is None
    assert study.offset(held, None) is None
    rows = {1: [(0, True, True), (200, False, True), (232, False, False), (450, True, True)]}
    out = study.visibility(rows)
    assert out['0-450']['longest'] == 2 and out['0-450']['isolated'] == 1
    assert out['200-450']['n'] == 2 and out['0-200']['n'] == 1


def test_saved_receipts():
    out = study.report()
    data = json.loads((study.ROOT/'receipts.json').read_text())
    assert out == json.loads((study.ROOT/'results.json').read_text())
    real = subprocess.check_output(['git', 'show', study.DESK])
    assert study.visibility(study.real(real)) == out['real']
    assert out['real']['0-450']['missing'] == 10
    earlier = json.loads((study.ROOT.parent/'cl860_edge_visibility'/'results.json').read_text())
    refs = {(r['seed'], r['role']): r for r in earlier['rows']}
    for r in data['rows']:
        original = refs.pop((r['seed'], r['role']))
        assert original['views']['100']['wrist'] == r['views']['0']['latest']
        assert original['miss']['xy_mm'][0] == r['truth']
        for v in r['views'].values():
            assert all(0 <= r['now']-p['stamp'] <= .085 for p in v['recent'])
    assert not refs
