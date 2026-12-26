from copy import deepcopy

from scripts.continual import size_play as run, size_play_score as score


def test_lossless_delta():
    old = [dict(x=0., y=[1, 2, 3], z=[None]), False]
    new = [dict(x=-0., y=[1., 2], z=[[1, 2]]), 0]
    patch = run.difference(old, new)
    assert run.packed(run.restored(old, patch)) == run.packed(new)
    assert not run.difference(old, deepcopy(old))


def test_size_mask_only():
    from scripts.continual import sensor_residual
    fit = sensor_residual.SensorError([[0.]*5]*5, [[.15,.72]]*5)
    before = fit.predict('local', 0., 1.2, True)
    with run.raw_size():
        raw = fit.predict('local', 0., 1.2, True)
        assert raw == (1.2, before[1])
    assert fit.predict('local', 0., 1.2, True) == before
    assert before[0] > raw[0]


def test_compare_shared_prefix():
    q = dict(gate=dict(read=.033, stamp=.022), ball=[12., 10., 4.], face=None, wrist=None)
    p = dict(q, ball=[12., 10., 5.])
    marks = dict(frames=[[.022, 4., None, None]])
    summary = score.verify_marks(dict(detections=[p]), dict(detections=[q]), marks, float('inf'))
    assert summary['changed'] == summary['measured'] == 1
    assert not summary['gate']


def test_calibration_exchange_on_archived_opening():
    data = run.read(run.ROOT/'results.json.gz')
    assert data['stats']['locked']['commands'] == [154621]
    for panel in run.PANELS:
        stats = data['stats'][panel]
        assert stats['zero']['runs'] == stats['other']['runs']
        assert stats['other']['held_grants'] == 0
        assert not any(stats['decisions'].values())
    a = run.read(run.baseline('locked', 2))[2]
    b = score.verified(run.ROOT, 'locked', 2, {})[2]
    assert a['contacts'] == b['contacts']
    q = [(t, u) for t, u in zip(a['trace'], b['trace'], strict=True)
         if t['choice'] and t['issued'] != u['issued']]
    assert len(q) == 11
    x, y = q[0]
    assert x['obs']['now'] > a['contacts'][0]['time']
    assert x['issued'][2]-y['issued'][2] == 360./4096
