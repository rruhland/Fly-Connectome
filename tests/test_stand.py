import numpy as np

from scripts.continual import stand, stand_score, stand_windows, stand_clearance


def test_table_height_preserved_until_after_the_projection():
    x = np.array([0.,-.6,.82,.5,-4.,-.1])
    def flight(state):
        np.testing.assert_allclose(state,[0.,-.47,.82,.5,-4.,-.1])
        return np.array([.1,.84,.23,.5,-4.,.4])
    np.testing.assert_allclose(stand.displaced(flight,x),[.1,.9,.23,.5,-4.,.4])
    np.testing.assert_array_equal(x,[0.,-.6,.82,.5,-4.,-.1])


def test_invalid_setup_rejected_and_correction_has_clearance():
    old,new = [stand.read(stand.ROOT/name) for name in ('rejected.json','clearance.json')]
    assert old['script']==new['script']==stand.digest(stand_clearance.__file__)
    assert len(old['rows'])==len(new['rows'])==34
    assert old['shoulder_min']<-.003 and new['shoulder_min']>.01
    for a,b in zip(old['rows'],new['rows'],strict=True):
        assert a['prefix']==b['prefix'] and not b['violations']
        assert any(v[1]=='table' and 'shoulder' in v[0] and v[2]<-.003 for v in a['violations'])


def test_teacher_offsets_and_recorded_comparisons():
    assert stand_score.evaluate()==stand.read(stand.ROOT/'results.json')
    with np.load(stand_windows.DATA) as w,np.load(stand.DATA) as d:
        ok = np.isfinite(w['witness'][1,:,4,0])
        np.testing.assert_array_equal(ok,d['witness'])
        np.testing.assert_allclose(d['goals'][ok,2,:5]+[0.,.065,.065,0.,0.],w['witness'][1,ok,4,7:12])
        np.testing.assert_allclose(d['goals'][ok,2,5],60*w['witness'][1,ok,4,0])
        assert not d['win'][~ok,128:].any()
