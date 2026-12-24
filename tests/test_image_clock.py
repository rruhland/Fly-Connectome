import gzip
import json
import math

import pytest

from scripts.continual import image_clock as study


def test_reproduce_and_check_forecast_timing():
    report = study.evaluate()
    assert report == json.loads((study.ROOT/'results.json').read_text())
    assert not report['passed']
    assert [k for k, x in report['comparisons'].items() if not x['passed']] == ['simple']
    rise = json.loads(study.RISE.read_text())['scores']
    for key, forecast in report['forecasts'].items():
        assert forecast['n'] == rise[key]['n']
        assert forecast['original']['median_abs'] == pytest.approx(rise[key]['error'])
        assert forecast['by100'] == rise[key]['by100']
    primary = [r for r in report['records'] if r['study'] == 'cl762']
    assert len({(r['seed'], r['flex'], r['level']) for r in primary}) == 48
    for row in primary:
        for key in ('one', 'two'):
            if key in row:
                e = row[key]['error_ms']
                assert e['oracle'] - e['original'] == pytest.approx(1000/30 - row['age'])


def test_archived_prefix_and_encoder_counts():
    prior = json.loads(study.PRIOR.read_text())
    path = study.ROOT.parent / study.STUDIES[-1] / 'part-0.json.gz'
    row = json.loads(gzip.decompress(path.read_bytes()))[1]
    stream = list(study.public(row['trace']))
    assert stream[-1][0] == 59/30
    assert all(type(c) is int for _, q, _ in stream for c in q)
    assert all(t >= stamp + .009 for t, _, images in stream for stamp, _ in images)
    predictions = study.predict(iter(stream), prior)
    for hit in row['contacts'][1:3]:
        for lead in (.167, .100):
            cutoff = hit['time'] - lead
            prefix = study.predict((x for x in stream if x[0] <= cutoff), prior)
            assert prefix == {t: v for t, v in predictions.items() if t <= cutoff}


def test_no_motion_no_evidence_and_delivery_order():
    clock = study.ImageClock([[0.]*8])
    for i in range(20):
        t = i/30
        assert clock.read(t, [0]*3, [(t-.02, [320, 315+i, 76])]) == 50
    with pytest.raises(ValueError, match='unavailable'):
        clock.read(20/30, [0]*3, [(20/30-.001, [320, 315, 76])])
    with pytest.raises(ValueError, match='Encoder clock'):
        clock.read(25/30, [0]*3, [])


@pytest.mark.parametrize('age', study.AGES)
def test_ideal_rigid_displacement_selects_corresponding_age(age):
    # Analytic signal with quantized triangular motion and exact linear interpolation.
    clock = study.ImageClock([[0.]*8])

    def motion(i):
        return 0 if i < 7 else 3 * (abs((i-7) % 8 - 4) - 4)

    for i in range(40):
        t = i/30
        stamp = t-.02
        index = (stamp-age/1000)*30
        j = math.floor(index)
        q = motion(j) + (index-j) * (motion(j+1) - motion(j))
        y = 315 - q * study.LEVER[0] * study.STEP
        result = clock.read(t, [motion(i), 0, 0], [(stamp, [320, y, 76])])
    assert clock.cost[study.AGES.index(age)] == pytest.approx(0., abs=1.e-12)
    assert abs(result-age) < 1.
    assert abs(result-age) == pytest.approx(20 / (1 + math.exp(max(clock.cost))))


def test_masked_mark_breaks_displacement_history():
    clock = study.ImageClock([[0.]*8])
    for i in range(15):
        face = None if i in (7, 10, 13) else [320, 310+i, 76]
        assert clock.read(i/30, [max(0, i-5), 0, 0], [(i/30-.02, face)]) == 50.
    assert clock.cost == [0., 0.]
