"""CL1808 passive replication from frozen files, without camera or simulator."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import wrist_motion_check as score
from scripts.continual.wrist_motion_check_images import replay, ROOT, moved
from scripts.continual.desk_cameras import Frame


def scene():
    rows = []
    for j, dy in enumerate([0.]*6+[20., 40., 60., 80.]):
        t = j*.032
        original = dict(mark=[100.+dy/4, 100.+dy, 10.], extent=11.)
        rows.append((t+.010, t, dict(genuine=original)))
    return rows


def test_local_line_and_streak():
    rows = scene()
    marks = rows[-1][2]
    marks['still'] = dict(marks['genuine'], extent=10.)
    marks['left'] = dict(mark=[100., 180., 10.], extent=12.)
    out = list(score.watch(rows))[-1]
    # dx dy = .25 dy^2 on three previous steps with dy in radii.
    assert out['slope'] == pytest.approx(.25 * 56/60)
    assert out['decisions']['local'] == ['genuine', 'still']
    assert out['decisions']['local-streak'] == ['genuine']
    assert out['decisions']['vertical'] == ['left']


def test_distractor_and_missing_packet_never_teach():
    rows = scene()
    old = list(score.watch(rows))
    altered = deepcopy(rows)
    altered[-2][2]['left'] = dict(mark=[90., 130., 10.], extent=30.)
    now = list(score.watch(altered))
    assert now[-1] == old[-1]
    assert old[:-1] == list(score.watch(rows[:-1]))
    repeated = rows[-2]
    now = list(score.watch(rows[:-1]+[repeated, (repeated[0], None, {})]+rows[-1:]))
    assert now[-1] == old[-1]
    assert all(not r['fresh'] and not r['decisions'] for r in now[-3:-1])


def test_age_absence_or_upward_reversal_prevents_match():
    rows = scene()
    for mark, dt in ((None, .01), ([102., 102., 10.], .01), ([120., 180., 10.], .069)):
        t = rows[-1][1]
        fork = (t+dt, t, dict(genuine=dict(mark=mark, extent=11.)))
        decision = list(score.watch(rows[:-1]+[fork]))[-1]
        assert not decision['decisions']['local']
    with pytest.raises(AssertionError):
        list(score.watch([(.001, .002, rows[-1][2])]))


def test_pose_projection_and_world_displacement():
    angle = np.radians(10.)
    a, b = np.cos(angle), np.sin(angle)
    fixed = dict(eye=[0., 0., 0.], axes=np.eye(3))
    now = dict(eye=[-.003, 0., .004], axes=[[a, b, 0.], [-b, a, 0.], [0., 0., 1.]])
    assert score.pose_change(fixed, now) == pytest.approx(dict(mm=5., degrees=10.))
    frame = Frame(np.array([.01, .2, .12]), np.zeros(3), np.eye(3))
    other = moved(lambda t: frame, -.04)(0.)
    np.testing.assert_allclose(other.ball, [-.03, .2, .12])
    np.testing.assert_allclose(frame.ball, [.01, .2, .12])
    assert other.base is frame.base and other.rotation is frame.rotation


def test_no_hidden_time_or_pose_dependency():
    old, = replay.load(replay.SOURCE/'prior-4.json.gz')
    views = replay.load(ROOT/'images-4.json.gz')
    readings = {d['stamp']: d for d in views['series']}
    clip = [d for d in old['detections'] if d['gate']['stamp'] <= .265]
    before = list(score.watch(score.paired(clip, readings, 'original')))
    for r in readings.values():
        r['original'].update(eye=None, axes=None, midpoint=999.)
    for d in clip:
        d['ball'] = [999., 999., 999.]
        d['wrist']['ball'] = None
    assert before == list(score.watch(score.paired(clip, readings, 'original')))
    assert before != list(score.watch(score.paired(clip, readings, 'late')))


def test_archive_and_independent_digests():
    assert replay.digest(ROOT/'PROTOCOL.md') == score.images.LOCK
    commands = paired = 0
    for i in range(28):
        view = replay.load(ROOT/f'images-{i}.json.gz')
        earlier = replay.load(replay.ROOT/f'view-{i}.json.gz')
        paired += view['paired']
        commands += view['commands']
        for new, old in zip(view['series'], earlier['stream'], strict=True):
            assert new['stamp'] == old['stamp']
            for age, delay in score.AGES.items():
                assert new[age]['found']['genuine']['digest'] == old[age]['digest']
                assert new[age]['midpoint'] == pytest.approx(np.mean(old['exposure'])-delay)
                if old['cases']:
                    assert new[age]['found'].keys() == set(score.KINDS)
    assert (commands, paired) == (2100, 645)


def test_all_grades_and_ledger_alignment():
    result = replay.load(ROOT/'results.json.gz')
    assert replay.pin(map(Path, result['pins'])) == result['pins']
    rows = [row for i in range(28) for row in score.grade(i, [])[0]]
    assert rows == result['rows']
    for age in score.AGES:
        data = [r for r in rows if r['age'] == age]
        assert score.report(data) == result['stats'][age]
        assert len(data) == 84
        first = [r for r in data if r['rescue']]
        assert [r['seed'] for r in first] == [178405,178406,178407,178408,178423,178424]
        assert all(r['hit'] < r['read'] < r['stop'] and r['group'] == 'blank' for r in first)
        assert all(r['side']['area'] == ['genuine'] for r in data if r['group'] == 'blank')


def test_supplemental_yaw_keeps_target_and_rotates_about_fixed_pivot():
    from scripts.continual.wrist_motion_check_yaw import yaw
    f = Frame(np.array([.01, .2, .12]), np.zeros(3), np.eye(3))
    at = yaw(lambda t: f, 6.)
    assert at(.15) is f
    for t, angle in ((.185, 3.), (.22, 6.), (.26, 6.)):
        turned = at(t)
        assert turned.ball is f.ball
        axis = np.array([0., -.30, 0.])
        np.testing.assert_allclose(turned.base, axis-turned.rotation@axis)
        np.testing.assert_allclose(turned.rotation.T@turned.rotation, np.eye(3), atol=1.e-12)
        assert np.degrees(np.arcsin(turned.rotation[1,0])) == pytest.approx(angle)


def test_yaw_grade_reproduction():
    from scripts.continual import wrist_motion_check_yaw as study
    result = replay.load(ROOT/'yaw.json.gz')
    assert replay.digest(ROOT/'YAW.md') == study.LOCK
    data = study.evaluate()
    assert result['cpu'] >= data['cpu'] > 0.
    for key in ('rows', 'stats', 'pins'):
        assert result[key] == data[key]
    baseline = replay.load(ROOT/'results.json.gz')
    assert len(result['rows']) == 8*len(score.AGES)*(1+len(study.TURNS))
    for age, summary in result['stats'].items():
        assert summary['0']['kept'] == baseline['stats'][age]['color']['local']['blank']['kept']
        assert not summary['0']['coherent']
