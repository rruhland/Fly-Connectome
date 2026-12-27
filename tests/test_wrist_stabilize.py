"""CL1810. Public-only decisions, image geometry and exact passive replay."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.continual import wrist_stabilize as eye
from scripts.continual import wrist_stabilize_pixels as pixels
from scripts.continual import wrist_stabilize_score as score
from scripts.continual import wrist_stabilize_rest as rest
from scripts.continual import wrist_stabilize_fall as fall
from scripts.continual import wrist_stabilize_clock as clock
from scripts.continual.wrist_stabilize_score import ROOT
from scripts.continual.wrist_streak_component import component


def history():
    pause = [eye.Sample(.03*i, (100.,100.,10.), 0., None) for i in range(6)]
    return pause + [eye.Sample(.18, (100.,120.,10.),20.,.4),
                    eye.Sample(.21, (100.,140.,10.),20.,.4)]


def current():
    return eye.Sample(.24, (108.,160.,10.),20.,.4)


def test_image_tilt_matches_component_and_extent():
    cv2 = pytest.importorskip('cv2')
    blank = np.full((240,180,3), 142, np.uint8)
    assert pixels.measure(blank)['mark'] is None
    for sign in (-1, 1):
        image = blank.copy()
        cv2.line(image, (90-18*sign, 75), (90+18*sign, 165), (15,126,248), 29)
        found = pixels.measure(image)
        assert found['mark'] == component(image)
        assert found['extent'] == pixels.extent(image, found['mark'])
        assert found['slope'] == pytest.approx(.4*sign, abs=.02)


def test_streak_orientation_is_discriminative():
    base = eye.evaluate(history(), current(), .25)
    assert eye.passes(base, 'interval') and eye.passes(base, 'tilt')
    assert not any(eye.passes(base, mode) for mode in ('line','step','secant','reversed'))
    shifted = replace(current(), mark=(118.,160.,10.))
    assert not eye.passes(eye.evaluate(history(), shifted, .25), 'tilt')
    other = replace(current(), slope=-.4)
    assert not eye.passes(eye.evaluate(history(), other, .25), 'tilt')


def test_uncertain_endpoint_and_streak_controls():
    h = history()
    h[-1] = replace(h[-1], slope=-.2)
    p = replace(current(), mark=(111.,160.,10.), slope=.8)
    result = eye.evaluate(h, p, .25)
    assert eye.passes(result, 'tilt') and not eye.passes(result, 'interval')
    assert result['sensitivity'] == pytest.approx(.5)
    still = replace(current(), mark=(100.,160.,10.), extent=0.)
    out = eye.evaluate(history(), still, .25)
    assert not eye.passes(out, 'tilt') and eye.passes(out, 'no_streak')


def test_unavailable_stale_repeated_or_reversed():
    h = history()
    for stamp, mark in [(.21,(108.,160.,10.)),(.24,None),(.24,(108.,130.,10.))]:
        assert eye.evaluate(h, replace(current(), stamp=stamp, mark=mark), .25) is None
    assert eye.evaluate(h, current(), .309) is None
    with pytest.raises(ValueError):
        eye.evaluate(h, current(), .239)
    with pytest.raises(ValueError):
        replace(current(), mark=(100.,100.,-1.))
    with pytest.raises(ValueError):
        replace(current(), slope=np.nan)


def test_distractors_and_hidden_labels_never_teach():
    rows = [(s.stamp+.01, s.stamp, {'genuine':dict(vars(s), ms=1.)})
            for s in history()+[current()]]
    before = list(score.replay_public(rows))
    changed = deepcopy(rows)
    for _, _, marks in changed:
        marks['genuine'].update(held=True, seed=999, yaw=-100., midpoint=-1.)
    changed[-2][2]['left'] = dict(vars(current()), mark=(200.,100.,10.))
    observed = list(score.replay_public(changed))
    assert observed[-1] == before[-1]
    assert list(score.replay_public(rows[:-1])) == before[:-1]
    repeated = list(score.replay_public(rows[:-1]+[rows[-2]]+rows[-1:]))
    assert not repeated[-2]['fresh'] and repeated[-1] == before[-1]


def test_stationary_reference_and_distance_scale():
    h = history()
    h[3] = replace(h[3], extent=4.)
    r, floor = rest.reference(h)
    assert r == 10. and floor == dict(tilt=11., pixels=2., single=2., rest=6.)
    assert rest.reference([replace(f, mark=None) for f in h[:3]] + h[3:]) is None
    for g in (2., 6., 9.81):
        def mark(t):
            return (100., 100.+.5*g*t*t*r/.020, 10.)
        h[-2] = replace(h[-2], mark=mark(.1))
        h[-1] = replace(h[-1], mark=mark(.13))
        p = replace(current(), mark=mark(.16))
        assert fall.acceleration(h, p) == pytest.approx(g)


def test_rigid_turn_is_inverse_change_of_view():
    from scripts.continual import wrist_stabilize_transfer as transfer
    from scripts.continual.desk_cameras import Rig, Frame
    f = Frame(np.array([.02,-.012,.183]), np.zeros(3), np.eye(3))
    camera = Rig().wrist(f)
    c, s = np.cos(np.deg2rad(6.)), np.sin(np.deg2rad(6.))
    rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    point = np.array([0.,-.30,0.])
    changed = Rig().wrist(replace(f, base=point-rot@point, rotation=rot))
    transformed = transfer.in_camera_frame(np.vstack([f.ball]*2), np.array([.10,.21]), 6.)
    np.testing.assert_allclose(transformed[0], f.ball, atol=1.e-12)
    np.testing.assert_allclose(camera.project(transformed[1]), changed.project(f.ball))


def test_earlier_camera_pins_and_primary_reproduction():
    data, _ = score.compute()
    stored = score.checked(ROOT/'results.json.gz')
    assert {k:stored[k] for k in data} == data
    assert len(data['primary']) == 2*3*(28+4*10)
    assert len(data['desk']) == 3*2*120
    assert data['stats']['turns']['tilt'] == 48
    assert data['stats']['passes'] and not data['stats']['transfers']
    assert all(not score.accepts(r, 'tilt', k) for r in data['primary'] if r['first']
               for k in ('empty','still','left','right','left20','right20'))


def test_supplemental_reproduction_and_negatives():
    for name, expected in [('rest', rest.compute()), ('fall', fall.compute()[0])]:
        stored = score.checked(ROOT/f'{name}.json.gz')
        assert {k:stored[k] for k in expected} == expected
    assert len(stored['lowered']) == 2*24*3*2
    assert sum(sum(x.values()) for x in stored['stats']['fall_rest']['controls'].values()) > 0


def test_clock_arithmetic():
    record = score.checked(ROOT/'clock.json.gz')
    assert clock.stats(record['rows']) == record['stats']
    assert record['stats']['n'] == len(clock.ANGLES)*6*2*clock.REPEATS
    assert all(r['correct'] and len(r['costs']) == clock.REPEATS for r in record['rows'])


def test_crop_fallback_and_boundaries():
    cv2 = pytest.importorskip('cv2')
    from scripts.continual import wrist_stabilize_crop as crop
    im = np.full((230, 310, 3), 150, np.uint8)
    assert crop.measure(im) == pixels.measure(im)
    for a,b in [(30,30), (180,150), (0,0), (289,209)]:
        cv2.rectangle(im, (a,b), (a+20,b+20), (15,126,248), -1)
        assert crop.measure(im) == pixels.measure(im)


def test_interleaved_measurement_counts_and_pins():
    from scripts.continual import wrist_stabilize_crop as crop
    data = score.checked(ROOT/'crop.json.gz')
    assert score.replay.digest(ROOT/'CROP.md') == crop.LOCK
    assert len(data['order']) == 720
    assert all(sum(j == i for j,_ in data['order']) == 20 for i in range(36))
    for name in ('full','crop'):
        assert data['stats'][name] == crop.stats(data['rows'][name])
    assert [r['digest'] for r in data['rows']['crop']] == [r['digest'] for r in data['rows']['full']]
