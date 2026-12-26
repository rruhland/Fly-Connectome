from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import paddle_future as f


def sample(i=1):
    return json.loads((f.PRIOR.parent/f'sample-{i}.json').read_text())


def model():
    return f.Session(np.array(json.loads(f.PRIOR.read_text())))


def test_future_marks_never_change_predictions_before_delivery():
    record = sample()
    a = model().drop(record)
    threshold = record['active']+.34
    for s,m in zip(record['samples'],record['marks'],strict=True):
        if s['sampled']>threshold and m[0]:
            m[0][1] -= 30.
    b = model().drop(record)
    assert len(a['rows'])==len(b['rows'])>10
    for p,q in zip(a['rows'],b['rows'],strict=True):
        if p['time']<=.34:
            assert p['forecast']==q['forecast']
        if 'visible' in p:
            assert p['delivery']>=p['stamp']>=p['time']+.082
    assert a['rows'][-1]['forecast']['online']!=b['rows'][-1]['forecast']['online']


def test_later_record_uses_previous_observations():
    s = model()
    s.drop(sample())
    second = s.drop(sample(2))['rows'][0]
    independent = model().drop(sample(2))['rows'][0]
    assert second['forecast']['online']!=independent['forecast']['online']
    for k in ('frozen','reset'):
        assert second['forecast'][k]==independent['forecast'][k]


def test_missing_frames_and_wrong_format_cannot_train():
    s = model()
    w = s.online.weights()
    record = sample()
    assert s.drop(dict(record,active=None))['state']=='inactive'
    assert s.drop(dict(record,marks=[[None]*3 for _ in record['marks']]))['state']=='missing rest view'
    with pytest.raises(ValueError):
        s.drop(dict(record,marks=[]))
    with pytest.raises(ValueError):
        s.drop(dict(record,version=2))
    with pytest.raises(ValueError):
        s.drop(dict(record,summary=dict(demo=True)))
    v = deepcopy(record)
    v['samples'][0]['stamp'] = v['samples'][0]['sampled']+10
    with pytest.raises(ValueError):
        s.drop(v)
    np.testing.assert_array_equal(w,s.online.weights())


def test_chronological_reader(tmp_path):
    paths = [tmp_path/f'{i}.json' for i in (1,2)]
    for i,p in enumerate(paths,1):
        p.write_text(json.dumps(sample(i)))
    assert [r['scored'] for r in f.review(paths)]==[18,17]
    with pytest.raises(ValueError):
        f.review(paths[::-1])
    with pytest.raises(ValueError):
        f.review([paths[0],paths[0]])


def test_native_body_channel_is_independent_of_missing_paddle(tmp_path):
    r = sample()
    profile = f.arm.Profile()
    expected = f.movement(r,profile)
    assert expected['state']=='scored'
    assert expected['online']['mae']<expected['frozen']['mae']
    assert f.movement(r,profile)['state']=='repeated motion'
    r['samples'],r['marks'] = [],[]
    path = tmp_path/'drop.json'
    path.write_text(json.dumps(r))
    report, = f.review([path])
    assert report['state']=='missing rest view' and report['motion']==expected
    r['exchanges'][-1]['ref'][2] += .02
    assert f.movement(r,profile)['state']=='reference changed between reads'


def test_native_radians_recover_public_desk_motion_predictions():
    from io import StringIO
    expected,profile = f.arm.Profile(),f.arm.Profile()
    counted = 0
    import subprocess
    try:
        raw = f.arm.logs.recorded()
    except subprocess.CalledProcessError:
        pytest.skip('Public real-bouncing object unavailable in this checkout')
    for key,tape in f.arm.logs.read(StringIO(raw)):
        # Reconstruct only the fields the movement reader consumes. These
        # records have no measured paddle center coordinates in the public CSV.
        rows = []
        def radians(angles):
            return [0.,*np.radians(angles).tolist(),0.,0.]
        previous = [0.]*6
        for t,u,q in tape:
            rows.append(dict(sampled=t/1000,q=radians(q),ref=previous,issued=radians(u)))
            previous = rows[-1]['issued']
        got = f.movement(dict(active=0.,exchanges=rows),profile)
        if got['state']=='check cadence':
            continue
        assert got['state']=='scored',key
        counted += 1
        np.testing.assert_allclose(got['online']['axes'],f.arm.grade(expected.follow(tape))['axes'],atol=1.e-8)
    assert counted==18
