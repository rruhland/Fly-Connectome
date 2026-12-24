import json
import numpy as np

from scripts.continual import active_ready as ready, disk_score as score
from scripts.continual import disk_practice as fit, empty_translation_score as prior


def test_conic_boundary_matches_rays_off_axis():
    n = np.array([.1, .8, .6])
    n /= np.linalg.norm(n)
    a = np.cross([0., 0., 1.], n)
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = np.arange(80)*2*np.pi/80
    pos = np.array([.042, -.052, .48])
    rim = pos+.076*(np.cos(t[:, None])*a+np.sin(t[:, None])*b)
    x, y, angle, small, large = fit.conic(pos[None], n[None], np.array([525.]), np.array([.076]))[0]
    uv = rim[:, :2]*525/rim[:, 2:]+[319.5-x, 239.5-y]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    coords = uv@np.array([[c, -s], [s, c]])/[large, small]
    np.testing.assert_allclose(np.sum(coords**2, axis=1), 1., atol=1.e-12)


def test_relative_measurements_ignore_common_rotation():
    x = np.array([[[328., 280., 6., 25., 76.], [332., 297., 8., 28., 77.],
                   [324., 263., 4., 22., 75.]]])
    c, s = np.cos(.14), np.sin(.14)
    other = x.copy()
    origin = np.array([319.5, 239.5])
    other[:, :, :2] = (x[:, :, :2]-origin)@np.array([[c, s], [-s, c]])+origin
    other[:, :, 2] += np.degrees(.14)
    np.testing.assert_allclose(fit.relative(x), fit.relative(other), atol=1.e-12)


def test_missing_view_abstains():
    assert score.vector([[], [], [], []]) is None
    prediction = score.read({'vertical':([[]]*4, [])}, 'both', {}, {})
    assert not prediction['used'] and prediction['broad'] == 0.


def test_registration_and_novel_camera_results():
    original = json.loads((prior.ROOT/'results.json').read_text())
    new = json.loads((score.ROOT/'results.json').read_text())
    assert not any(original[k]['passed'] or new[k]['passed'] for k in fit.MODES)
    assert new['both']['passed'] and new['both']['scores']['broad']['within'] == 33
    assert not {r['seed'] for r in original['rows']} & {r['seed'] for r in new['both']['rows']}


def test_final_reference_and_motion_limits():
    for sign in (-1, 0, 1):
        m = ready.movement(sign)
        x = np.array([r['issued'] for r in m['trace']])
        assert len(x) == 180 and np.max(abs(x)) <= 3
        assert np.max(abs(np.diff(x, axis=0))) <= 8*360/4096
        np.testing.assert_array_equal(x[-1], 0.)
        assert not any(m['sensors'][-1]['q'])
        assert max(abs(v) for v in m['trace'][-1]['measured']) < .1
