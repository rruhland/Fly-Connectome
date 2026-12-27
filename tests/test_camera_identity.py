"""CL1845. Optical consistency checks on public, offline numeric observations."""
from copy import deepcopy
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from xml.etree import ElementTree

import pytest

from scripts.continual import camera_identity as check, camera_identity_log as local
from scripts.continual import camera_identity_plot as plot, camera_identity_score as score
from scripts.continual import ready_phase_audit_score as archive


def pair(*, skew=.004):
    """Two ideal arcs touching at t=0, with a speed change in both coordinates."""
    def sample(t):
        vx, vy = (-3., -100.) if t < 0 else (4., 60.)

        def gap(u):
            return check.CONTACT_GAP + vy*u - .5*check.GRAVITY*u*u

        # Simple pinhole relation with unknown focal length and camera offset.
        z = gap(t+skew)
        r = 500. / (16. + z)
        return check.Frame(t, t+.016, .3+vx*t, gap(t), t+skew, 120.+10.*r, r)
    return [sample(t) for t in (-.048, -.016, .016, .048)]


def test_ideal_projective_retracing_and_side_intersection():
    frames = pair()
    estimate = check.measure(frames)
    assert estimate['horizontal'] == pytest.approx(0)
    assert estimate['side'] == pytest.approx(0)
    assert estimate['learned'] == pytest.approx(0)
    assert abs(estimate['fixed']) > .01
    assert abs(check.measure(frames, simultaneous=True)['learned']) > .5
    assert check.meeting(frames)['gap'] == pytest.approx(check.CONTACT_GAP)
    assert check.meeting(frames)['between']
    assert estimate['crossing'] == pytest.approx(0)


def test_no_outgoing_observation_changes_the_calibration():
    frames = pair()
    altered = [*frames[:2], *(replace(f, x=1., y=190., gap=4.) for f in frames[2:])]
    assert check.measure(frames)['slope'] == check.measure(altered)['slope']
    assert check.measure(altered)['learned'] != pytest.approx(0)


@pytest.mark.parametrize('axis,sign', score.DIRECTIONS)
def test_one_radius_substitutions_and_nonoverlap(axis, sign):
    frames = pair()
    assert check.consistent(check.measure(frames), 'learned')
    shifted = score.shift(frames, (2, 3), axis, sign)
    changed = check.measure(shifted)
    assert not check.consistent(changed, 'learned')
    assert changed['horizontal' if axis==0 else 'learned'] == pytest.approx(sign if axis==0 else -sign)
    # Non-overlap does not imply either candidate is genuine.
    fork = score.shift(shifted, (2, 3), axis, -sign)
    assert check.consistent(check.measure(fork), 'learned')


def test_clock_derivative_and_boundary():
    frames = pair()
    d = check.clock_margin(frames)
    assert d['boundary'] == 'residual'
    for ms in (-10, -1.2, .8, 10):
        estimate = check.measure(frames, offset=ms*.001)
        assert estimate['learned'] == pytest.approx(ms*d['radii_per_ms'])
    assert check.consistent(check.measure(frames, offset=.000999*d['margin_ms']), 'learned')
    assert not check.consistent(check.measure(frames, offset=.001001*d['margin_ms']), 'learned')


@pytest.mark.parametrize('which', range(4))
def test_reused_and_missing_wrist_do_not_prove_a_rise(which):
    for patch in (dict(repeated=True), dict(wt=None, y=None, radius=None)):
        frames = pair()
        frames[which] = replace(frames[which], **patch)
        assert check.measure(frames)['learned'] is None
        assert check.clock_margin(frames) is None
        assert check.consistent(check.measure(frames), 'side')


def test_timing_and_ill_formed_frames():
    frames = pair()
    for patch in (dict(read=-1.), dict(wt=1.), dict(y=None), dict(radius=0), dict(gap=float('nan'))):
        with pytest.raises(ValueError):
            replace(frames[0], **patch)
    with pytest.raises(ValueError):
        check.measure(frames[::-1])
    frames[0] = replace(frames[0], wt=frames[0].t-.036)
    assert check.measure(frames)['learned'] is None
    frames = pair()
    frames[1] = replace(frames[1], y=frames[0].y)
    assert check.measure(frames)['slope'] is None


def test_side_check_requires_a_descending_crossing():
    marks = pair()
    marks[1] = replace(marks[1], gap=marks[0].gap+.1)
    r = check.measure(marks)
    assert r['crossing'] is None and not check.consistent(r, 'side')
    assert check.crossing(replace(marks[0], gap=25.), replace(marks[1], gap=24.9)) is None


def test_local_prefix_and_uncertain_evidence():
    data = archive.example()
    short = deepcopy(data)
    archive.drop_mark(short, 6)
    short['exchanges'].pop()
    assert local.inspect(short) == local.inspect(data)
    for mode in ('held', 'reuse', 'absent'):
        row, = local.inspect(archive.altered(data, 20., 4, mode))['events']
        assert not row['prior_rise'] and row['timing'] is None
    archive.drop_mark(short, 5)
    short['exchanges'].pop()
    row, = local.inspect(short)['events']
    assert 'missing' in row and not row['prior_rise']


def test_private_metadata_stays_out_of_output(tmp_path):
    path = tmp_path/'private-name.json'
    record = archive.example()
    record['summary']['metadata'] = 'DO_NOT_ECHO'
    content = json.dumps(record)
    path.write_text(content)
    cmd = [sys.executable, '-B', '-m', 'scripts.continual.camera_identity_log', str(path)]
    out = subprocess.check_output(cmd, text=True)
    assert 'DO_NOT_ECHO' not in out and path.name not in out and str(tmp_path) not in out
    assert json.loads(out) == local.inspect(record)
    assert path.read_text() == content
    link = tmp_path/'link.json'
    link.symlink_to(path)
    assert 'skipped' in local.read(link)
    path.write_text('invalid DO_NOT_ECHO')
    bad = subprocess.run(cmd, text=True, capture_output=True)
    assert bad.returncode == 1 and 'DO_NOT_ECHO' not in bad.stdout and not bad.stderr


def test_next_gap_grade_needs_a_new_read():
    _, _, c, d = pair()
    target = replace(d, t=d.t+.032, read=d.read+.032)
    assert score.future(c, d, target)['next_error'] is not None
    assert score.future(c, d, None)['next_error'] is None
    assert score.future(c, d, replace(target, read=d.read, t=d.t+.016, wt=d.wt))['next_error'] is None


def test_replay_inputs_and_counterexamples():
    data = json.loads(gzip.decompress(score.RESULT.read_bytes()))
    assert data['stats'] == score.summarize(data['rows'])
    for name, expected in data['pins'].items():
        if not name.startswith(archive.VERSION+':'):
            assert sha256(Path(name).read_bytes()).hexdigest() == expected
    modes = data['stats']['modes']
    assert [modes[k]['n'] for k in score.REPORTS] == [13, 7, 4, 6, 2, 3, 1, 2]
    assert modes['learned']['shifts'] == {'first':9, 'following':11, 'both':2, 'anchor':5}
    assert modes['learned']['matched'] == 11
    assert modes['learned']['lead100'] == 6
    assert all(r['donor'] is None or r['donor']['seed'] != r['seed'] for r in data['rows'])
    assert all(not all(r['pair']['flags'][k] for k in ('learned', 'earlier', 'later')) for r in data['rows'])
    margins = [r['portable']['timing']['margin_ms'] for r in data['rows'] if r['portable']['timing']]
    assert len(margins) == 6 and median(margins) == pytest.approx(2.36405, abs=.00001)
    real = [v for v in data['real'].values() if v]
    assert len(real) == 7 and min(q['z'] for q in real) > 0.
    assert sum(q['side'] for q in real) == 2
    assert sum(q['accepted_shifts'][2][3] for q in real) == 4
    figure = plot.svg(data)
    assert (score.ROOT/'timing.svg').read_text() == figure
    assert ElementTree.fromstring(figure).tag.endswith('svg')


def test_portable_source_and_standalone_smoke():
    from scripts.continual import camera_identity_bundle as bundle

    bundle.verify()
    assert list(local.lines({'skipped': 'Unreadable or incomplete record'})) == [
        'Skipped. Unreadable or incomplete record']
    source = bundle.examples()['disagreement']
    source['marks'][3][2] = source['onset']['wrist'][3] = None
    result = local.inspect(source)
    assert result['events'][0]['prior_rise'] and result['events'][0]['timing'] is None
    assert 'Gripper versus side vertical unavailable.' in list(local.lines(result))
    assert 'Approach 2 has missing wrist.' in list(local.lines(result))
    assert result['events'][0]['wrist'][0]['skew_ms'] == pytest.approx(4)
