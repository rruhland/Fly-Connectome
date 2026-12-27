import gzip
from hashlib import sha256
import json
from math import radians, tan
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import resting_pitch as pitch, resting_grip as grip
from scripts.continual import resting_pitch_score as scoring, resting_pitch_reissue as proxy
from scripts.continual.resting_pitch_transfer import retrieve, OUT as TRANSFER


def test_flight_component_removes_unknown_velocity_at_irregular_times():
    times = [0., .029, .067, .098, .135, .173, .200]
    k = -tan(radians(8.5))
    for vx in (-230., 0., 120.):
        def image(t):
            y = 33+105*t+4905*t*t
            return 11+vx*t+k*y, y
        points = [(i, t, *image(t), 20, 340) for i, t in enumerate(times)]
        num, den = pitch.component(points, 20., False)
        assert num/den == pytest.approx(k)
        assert pitch.component(points[:4], 20., False) is None
        assert pitch.component(points[:2]+points[-3:], 20., False) is None
    assert pitch.gravity([]) is None


def test_previous_record_only_and_pitch_sign():
    setup = grip.Grip()
    assert setup.before_ready(1.) == 1.
    record = json.loads(gzip.decompress((scoring.ROOT.parent/
                        'cl1693_response_trial/erase-0.json.gz').read_bytes()))
    for row in record:
        estimate = setup.before_ready(row['cue']['estimate'])
        public = scoring.sensor(row)
        if row['offer']==0:
            assert estimate == public.prior
        if row['offer']==1:
            assert estimate < -2.5
        setup.finish(row['detections'], row['leveling'], row['prefix']['prep'][-1]['encoder'][1:4])
    before = setup.before_ready(None)
    setup.finish([], {'raw':None}, [])
    assert setup.before_ready(None) == before
    with pytest.raises(ValueError):
        setup.finish(record[0]['detections'], record[0]['leveling'], [0., 0.])


def test_grip_retrieval_excludes_unknown_appearances():
    a, b = (.31, 1., 23., 87.), (.25, 2., 25., 98.)
    memory = [(a, 2.), (a, 3.), (b, -4.)]
    assert retrieve(memory, a, None) == (2.5, 2)
    assert retrieve(memory[-1:], a, 1.) == (1., 0)
    assert retrieve(memory, None, None) == (None, 0)


def test_position_projection_and_identity():
    example = json.loads(gzip.decompress(scoring.SOURCE.read_bytes()))['rows'][0]
    p, u = np.array(example['params']), np.array(example['tape'])
    updated, command, n = proxy.change(p, u, -1.68, 'origin')
    np.testing.assert_allclose(updated, p, atol=1.e-10, rtol=0.)
    np.testing.assert_array_equal(command, u)
    assert n==0 and proxy.reference(-98.)==11 and proxy.reference(98.)==-11
    updated, command, n = proxy.change(p, u, 0., 'angle')
    np.testing.assert_allclose(updated, p, atol=1.e-10, rtol=0.)
    np.testing.assert_array_equal(command, u)


def test_saved_records_pins_and_counts():
    a, b, c = [json.loads(gzip.decompress(path.read_bytes())) for path in
               (scoring.OUT, proxy.OUT, TRANSFER)]
    for record in (a, b, c):
        for path, digest in record['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    late = a['stats']['later']
    assert late['large']['pooled']['correct']==late['large']['pooled']['n']==45
    assert late['all']['grip']['mae'] < late['all']['fall']['mae']
    assert b['stats']['origin']['grip']['groups']==[0, 1, 1, -1]
    assert c['stats']['returned']['keyed']['within']==12
