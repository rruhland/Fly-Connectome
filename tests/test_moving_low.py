import numpy as np
import pytest

from scripts.continual import moving_low as m, moving_low_score as s


def trace():
    frames = []
    for i in (-3, -2, -1, 0, 1):
        t = 33.28*i
        gap = (26.+max(-2.*t, 1.24*t)-m.GRAVITY*t*t/2.)/20.
        frames.append(s.size.view.lens.Mark(100.+t, 115.+t, gap, .1))
    enc = [(0., 0., 0.), (33., 0., 0.), (66., 0., 0.), (99., 0., 0.),
           (115.+33.28, 0., 100.), (199., 2., -200.)]
    return frames, enc


def test_stationary_fit():
    marks, enc = trace()
    e = m.infer(marks, enc)
    assert e['full'] == e['static'] == e['reverse'] == e['equal']
    # Check against direct conditioning of a five-dimensional Gaussian.
    prior = np.array([26., 2., 1.24])
    basis = np.array([[4., 0., 0.], [0., .5, 0.], [0., .31, .3]])
    cov = basis@basis.T
    weights, speeds = [], []
    for c in m.OFFSETS:
        dt = np.arange(-3, 2)*33.28-c
        design = np.column_stack([np.ones(5), np.maximum(0., -dt), np.maximum(0., dt)])
        obs = np.array([p.gap*20. for p in marks])+.5*m.GRAVITY*dt**2
        err = obs-design@prior
        noise = design@cov@design.T+9.*np.eye(5)
        weights.append(np.exp(-.5*err@np.linalg.solve(noise, err))/np.sqrt(np.linalg.det(noise)))
        speeds.append((prior+cov@design.T@np.linalg.solve(noise, err))[2])
    assert e['speed'] == pytest.approx(np.average(speeds, weights=weights))
    assert e['full'] == pytest.approx(e['offset']+2.*e['speed']/m.GRAVITY)
    assert m.infer(marks, enc, stamped=True)['full'] == pytest.approx(e['full'])


def test_future_commands_and_sensing_excluded():
    marks, enc = trace()
    a = m.infer(marks, enc)
    enc[-2] = (enc[-2][0], 0., -1000.)
    enc[-1] = (199., -450., 600.)
    assert m.infer(marks, enc) == a
    enc[-3] = (99., 0., 20.)
    b = m.infer(marks, enc)
    assert b['full'] < a['full'] < b['reverse']


def test_missing_frames_and_early_clock():
    marks, enc = trace()
    assert m.infer(marks[-3:], enc) is None
    assert m.infer(marks, []) is None
    marks[-1] = s.size.view.lens.Mark(150., 149., 5., .1)
    assert m.infer(marks, enc) is None


def test_paired_results():
    data = s.read(s.ROOT/'results.json.gz')
    for k,groups in data['rows'].items():
        assert s.grade(groups, k == 'desk') == data['stats'][k]
    assert data['stats']['desk']['contrasts']['position']['wins'] == 8
    assert data['stats']['even']['contrasts']['position']['gain'] < 0
