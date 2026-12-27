"""CL1647. Boundary tests and reproduction from public detection histories."""
from dataclasses import replace
import json

import pytest

from scripts.continual import reversal_evidence as model
from scripts.continual import reversal_evidence_score as study


def sample(i):
    t = i / 30
    mark = [0., 50. + 20. * max(i - 14, 0), 20.]
    return model.Frame(t, t + .007, mark, [0., 250., 80.], dict(stamp=t - .005, ball=mark))


def test_clock_and_duplicated_wrist():
    frames = [sample(i) for i in range(20)]
    frames[18] = replace(frames[18], wrist=frames[17].wrist)
    rows = model.observe(frames)[0]['rows']
    assert rows[6]['hand'] == rows[5]['hand']
    assert rows[7]['hand'][0] == frames[17].wrist['stamp']
    frames[18] = replace(frames[18], wrist=dict(stamp=frames[17].wrist['stamp'], ball=None))
    with pytest.raises(ValueError, match='Wrist'):
        model.observe(frames)
    frames[18] = replace(frames[18], wrist=frames[19].wrist)
    with pytest.raises(ValueError, match='Wrist'):
        model.observe(frames)
    frames[18] = replace(sample(18), read=frames[17].read)
    with pytest.raises(ValueError, match='Side'):
        model.observe(frames)


def test_shared_batches_and_calibration():
    frames = [sample(i) for i in range(24)]
    for i in range(6):
        frames[i] = replace(frames[i], ball=[0., 50., 18.])
    frames[11] = replace(frames[11], read=frames[12].read)
    frames[17] = replace(frames[17], read=frames[18].read)
    original, _ = model.observe(frames)
    assert original['side'] == 19.
    frames[17] = replace(frames[17], ball=[0., 310., 10.])
    frames[18] = replace(frames[18], ball=None)
    changed, _ = model.observe(frames)
    assert original['rows'][:7] == changed['rows'][:7]
    assert original['rows'][6]['anchor'] == 16
    assert original['rows'][7:] != changed['rows'][7:]


def test_velocity_threshold_and_flight_time():
    assert model.velocity({0.: [0., 10.], .04: [0., 8.]}, 20., .091, .03)[0] is None
    assert model.velocity({0.: [0., 10.], .09: [0., 8.]}, 20., .091, .03)[0] is None
    frames = [sample(i) for i in range(20)]
    j, eta = next(model.anchors(frames, 18, 20.))
    assert j == 17
    dt = eta - frames[j].stamp
    assert (.6 + 9.81 / 60.) * dt + .5 * 9.81 * dt**2 == pytest.approx(.12)
    assert model.predict((), (), 1., -.15, .0)['wrist'] == 1.
    assert model.predict((), (), 0., -.1, .0)['clock'] == 0.
    assert sum(model.predict((), (), None, -.5, .0).values()) == 0.


def test_only_one_vote_per_earlier_offer():
    yes = model.Example(.3, -.4, .1, True)
    no = model.Example(.2, .7, .2, False)
    practice = ((yes,) * 100, ())
    recent = ((no,), (no,))
    p = model.predict(practice, recent, .3, -.4, .1)
    assert (p['carry'], p['frozen'], p['cold']) == (1 / 3, 1., 0.)
    assert model.predict(practice, recent, .3, None, None)['carry'] == p['phase']
    assert model.predict(((yes,),) * 7, recent, .3, -.4, .1)['carry'] == 1.


def test_no_masked_center_or_derived_field_can_teach():
    records = study.read(study.path(study.PANELS['wait'], 0))
    baseline = study.session(records, (), 0, False)
    for record in records:
        _, hidden = study.mask(study.views(record), record['offer'] % 3)
        for j in hidden:
            record['detections'][j]['ball'] = [10., -1.e6, 29.]
        for row in record['trace']:
            row['obs']['samples'] = []
            row['choice'] = True
    assert study.session(records, (), 0, False) == baseline


def test_reversal_timing():
    result = study.read(study.ROOT / 'results.json.gz')
    native = [r for r in result['rows'] if r['panel'] == 'native' and r['rise']]
    assert len(native) == 9
    active, = [r for r in native if r['clock']['active']]
    assert active['seed'] == 164212 and active['descent'] is None
    assert 0 < .120 - active['age'] < .008
    assert active['clock']['next_velocity'] is None
    assert sum(r['clock']['stopped'] for r in native) == 5
    assert sum(r['rise'] and r['age'] <= .120 - 1 / 30 for r in result['rows']
               if r['panel'] != 'native') == 5


def test_public_reproduction():
    result = study.run()
    assert json.loads(json.dumps(result, allow_nan=False)) == study.read(study.ROOT / 'results.json.gz')
    assert len(result['missing']) == 29
    s = result['stats']
    assert s['test']['n'] == 246 and s['test']['rises'] == 98
    assert s['after_down']['models']['clock']['hits'] == s['after_down']['rises'] == 46
    assert s['test']['models']['frozen']['carry_gains'] == 3
    assert s['test']['models']['frozen']['carry_losses'] == 0
    assert s['omit0']['models']['carry']['brier'] > s['omit0']['models']['frozen']['brier']
    assert s['hold']['models']['clock']['false'] == 9


def test_no_absolute_release_clock():
    frames = [sample(i) for i in range(19)]
    shifted = [replace(f, read=f.read + 100, stamp=f.stamp + 100,
                       wrist=dict(f.wrist, stamp=f.wrist['stamp'] + 100)) for f in frames]
    for a, b in zip(model.observe(frames)[0]['rows'], model.observe(shifted)[0]['rows'], strict=True):
        assert a['phase'] == pytest.approx(b['phase']) if a['phase'] is not None else b['phase'] is None
        assert a['predictions'] == b['predictions']
