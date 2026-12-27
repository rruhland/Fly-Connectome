"""Independent checks for the CL1778 offline reader."""
import gzip
import json
from math import isclose, log1p
from pathlib import Path
from random import Random
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import drop_response_check as eye
from scripts.continual import drop_response_check_kit as kit
from scripts.continual import drop_response_check_laws as laws
from scripts.continual import drop_response_check_ready as ready

ROOT = Path('artifacts/cl1778_drop_response_check')


def arc(times, touch=7., down=1.15, up=.71):
    return [31.-.5*eye.G*(t-touch)**2+(-down if t < touch else up)*(t-touch) for t in times]


def test_noiseless_speed_and_time_without_center():
    times = [-99., -66., -33., 0., 33., 66.]
    for t in (-31., -5., 0., 31.):
        y = arc(times, t)
        y[3] = 999.
        estimate = eye.launch(times, y, 0.)
        assert estimate['time'] == pytest.approx([t, t])
        assert estimate['lower'] == pytest.approx(.71)
        assert estimate['upper'] == pytest.approx(.71)
        assert eye.point(times, y)['speed'] == pytest.approx(.71)
        assert eye.launch([-s for s in times[::-1]], y[::-1], 0.)['lower'] == pytest.approx(1.15)
    assert eye.launch(times, arc(times, 32.5), 0.) is None


def test_camera_translation_shifts_both_extrema():
    times = [-99., -66., -33., 0., 33., 66., 99.]
    y = arc(times)
    a = eye.launch(times, y, 2.)
    for drift in (-.060, .15):
        b = eye.launch(times, [z-75.+drift*t for t, z in zip(times, y)], 2.)
        assert a['time'] == pytest.approx(b['time'])
        for k in ('lower', 'upper'):
            assert b[k] == pytest.approx(a[k]+drift)


def test_feasible_noisy_histories_and_nested_tolerance():
    rng = Random(1778)  # Synthetic arithmetic only.
    for _ in range(500):
        touch = rng.uniform(-27., 27.)
        up = rng.uniform(.2, 2.)
        ts = [-92., -62., -30., 0., 31., 60., 99.][:rng.choice([6, 7])]
        ys = [y+rng.uniform(-2., 2.) for y in arc(ts, touch, rng.uniform(.3, 2.), up)]
        a = eye.launch(ts, ys, 2.)
        b = eye.launch(ts, ys, 3.)
        assert b['lower'] <= a['lower']+1.e-10 <= up+1.e-9
        assert b['upper'] >= a['upper']-1.e-10 >= up-1.e-9
        assert a['time'][0] <= touch <= a['time'][1]


def test_compare_independent_fixed_time_vertices():
    # Independent linear programming at 31 fixed times per example.
    import numpy as np
    from scipy.optimize import linprog

    for touch in (-11., 14.):
        times = np.array([-96., -64., -32., 32., 64., 96.])
        y = np.array(arc(times, touch)) + [1., -.5, -.1, .6, -.2, 1.]
        fit = eye.launch(times, y, 2.)
        values = []
        for t in np.linspace(*fit['time'], 31):
            dt = times-t
            X = np.stack([np.ones_like(dt), np.minimum(dt, 0.), np.maximum(dt, 0.)], axis=1)
            target = y+.5*eye.G*dt**2
            for sign in (-1., 1.):
                result = linprog([0., 0., sign], np.vstack([X, -X]),
                                 np.r_[target+2., 2.-target], bounds=(None, None))
                assert result.success
                values.append(result.x[2])
        assert min(values) >= fit['lower']-1.e-7
        assert max(values) <= fit['upper']+1.e-7
        assert min(values) == pytest.approx(fit['lower'], abs=.003)
        assert max(values) == pytest.approx(fit['upper'], abs=.003)


def test_invalid_schedules():
    with pytest.raises(ValueError):
        eye.launch([-1., -1., 1., 2.], [0.]*4, 1.)
    with pytest.raises(ValueError):
        eye.launch([-3., -1., 1., 2.], [0.]*4, -1.)
    with pytest.raises(ValueError):
        eye.launch([-3., -1., 1., 2.], [0., float('nan'), 0., 0.], 1.)
    with pytest.raises(ValueError):
        eye.launch([-1., 1., 2.], [0.]*3, 1.)
    assert eye.launch([-3., -2., -1., 1., 2.], [0., 100., 0., 0., 0.], 1.) is None
    assert eye.interpolated([(1., 0.), (3., 1.)], 2.) == .5
    assert eye.interpolated([(1., 0.), (3., 1.)], 3.01) is None


def test_vertical_increment_and_model_inverse():
    for e in (.46, .62, .84, 1.):
        assert eye.extra(.55, e)*(1.+e)/1000+.55 == pytest.approx(eye.TARGET)
        assert eye.extra(1., e) == 0.
    for model in laws.LAWS.values():
        for edge in (0., .3, 1.):
            q = model['q']*(1.+4*edge**2)
            a = model['a']
            slopes = []
            for j in (.05, .3, 1., 2., 3., 5.):
                u, derivative = laws.closing(model, j, edge)
                w = j*(1.+q)-u
                if a:
                    assert log1p(-a*w)+a*w == pytest.approx(log1p(a*u)-a*u, abs=1.e-12)
                else:
                    assert w == pytest.approx(u*model['e'])
                slopes.append(derivative)
                step = 1.e-6
                finite = (laws.closing(model, j+step, edge)[0]-laws.closing(model, j-step, edge)[0])/(2*step)
                assert derivative == pytest.approx(finite)
            assert min(slopes) >= .5 and slopes == sorted(slopes)
    for k in ('constant', 'speed', 'disk', 'both'):
        assert laws.closing(laws.LAWS[k], 2.*1.62, 0.)[0] == pytest.approx(2.)


def test_law_envelopes_cover_intermediate_settings():
    for setting in laws.LAWS.values():
        bounds = laws.envelope(setting, (.1, 8.), (.1, 1.))
        for n in range(80):
            d = .1+.1*n
            for v in (.1, .6, .99):
                for edge in (0., .25, .5, .75, 1.):
                    u0 = laws.closing(setting, d+v, edge)[0]
                    u1 = laws.closing(setting, d+eye.TARGET, edge)[0]
                    for key, value in [('required', u1-d), ('added', max(0., u1-u0))]:
                        lo, hi = bounds[key]
                        assert lo-1.e-8 <= 1000*value <= hi+1.e-8


def example(name='simulated'):
    with ZipFile(kit.PACKAGE) as z:
        return json.loads(z.read(name+'.json'))


def test_reader_covers_missing_and_rejected_slots():
    data = example()
    assert ready.inspect(data)['primary']['above_50']
    assert ready.inspect(example('missing'))['status'] == 'no second low'
    for s in data['samples']:
        s['point'] = [0., 0., 0.]
    assert ready.inspect(data)['point_field']
    frames, survey, _ = ready.fields.read(data)
    marks = ready.samples(frames, ready.fields.held(frames, survey))
    bad = marks[eye.second(marks)+2].stamp
    for s in data['samples']:
        if isclose((s['stamp']-data['active'])*1000, bad):
            s['point'] = None
    assert ready.inspect(data)['status'] == 'missing window'


def test_bad_file_formats_and_timing():
    for bad in ({}, {'version': 1}, {'summary': {'demo': True}}):
        if not bad:
            bad = {'samples': []}
        with pytest.raises(ValueError):
            ready.inspect({**example(), **bad})
    data = example()
    data['samples'][0]['stamp'] = data['samples'][0]['sampled']+.01
    with pytest.raises(ValueError):
        ready.inspect(data)


def test_isolated_command_and_no_file_writes(tmp_path):
    with ZipFile(kit.PACKAGE) as z:
        z.extractall(tmp_path)
    private = tmp_path/'sensitive-name.json'
    private.write_text('{}')
    (tmp_path/'symlink.json').symlink_to(private)
    before = set(tmp_path.iterdir())
    result = subprocess.run([sys.executable, '-I', '-B', 'review.pyz', '.', '--json'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert 'sensitive-name' not in result.stdout and not result.stderr
    assert json.loads(result.stdout)['summary']['by_status']['unsupported record'] == 2
    assert before == set(tmp_path.iterdir())


def test_archived_decisions():
    recorded = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    assert recorded['gates'] == dict(gap=True, wide=False, fixed=True, desk=False)
    assert [r['id'] for r in recorded['desk'] if r['cases']['wide'].get('above_50')] == [52, 56]
    for k in ('uniform-instant', 'locked-instant'):
        assert recorded['stats'][k]['fixed']['correct'] == 6
        assert recorded['stats'][k]['wide']['correct'] == 0
    rows = json.loads((ROOT/'coverage.json').read_bytes())['rows']
    assert len(rows) == 134 and sum(r['estimated'] for r in rows) == 111
    assert sum(r['flagged'] for r in rows) == 14
    assert all(r['true_large'] and r['active'] for r in rows if r['flagged'])
    assert [r['id'] for r in rows if r['true_large'] and not r['active']] == [177405, 177423]
