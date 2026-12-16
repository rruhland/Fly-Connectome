import numpy as np
from scripts.continual import error_archive as memory,error_archive_score as paired
from scripts.continual import center_panel_score as starts,active_surfaces_score as switches
from scripts.continual.active_surfaces import Estimates


def test_recent_and_persistent_weights():
    rng = np.random.default_rng(31)
    h = memory.History()
    assert np.array_equal(h.long.read(),np.zeros(2))
    for n in range(12):
        d = rng.normal(size=(6,2))
        e = d@np.asarray([-.1,.08]) if n%4<2 else np.zeros(6)
        h.update(d,e)
        for a,count in ((h.long,n+2),(h.short,min(n+2,3))):
            assert len(a.w)==len(a.theta)==count
            assert np.all(a.w>=0)
            np.testing.assert_allclose(a.w.sum(),1.)
            assert np.isfinite(a.read()).all()
        np.testing.assert_array_equal(h.long.theta[-1],h.predict()['last'])


def test_prediction_prefix_and_later_write():
    model = memory.motor.Motor(False)
    examples = memory.inputs(set())
    def session():
        return list(memory.stream(model,examples,memory.ORDERS[0]))
    old = session()
    launch,h,labels = examples[6]
    tick,x = labels[24]
    labels[24] = tick,x+np.array([0.,.5,0.,0.,0.,0.])
    new = session()
    for i in range(7):
        assert old[i]['theta']==new[i]['theta']
    assert old[7]['theta']['archive']!=new[7]['theta']['archive']


def test_active_latest_matches_screen():
    h = memory.History()
    a = Estimates('last')
    rng = np.random.default_rng(43)
    f = np.arange(6.)
    for i in range(8):
        d = rng.normal(size=(6,2))
        y = rng.normal(size=6)
        np.testing.assert_array_equal(h.predict()['last'],a.read(f,d)[1])
        h.update(d,y-f)
        a.write(f,d,y,None)
        assert a.count==i+1


def test_three_physical_sessions():
    assert paired.report()==memory._read(memory.ROOT/'scores.json')


def test_uninterrupted_games():
    assert starts.report()==memory._read(starts.ROOT/'results.json')


def test_altered_games():
    assert switches.report()==memory._read(switches.ROOT/'results.json')


def test_future_camera_diagnostic():
    from scripts.continual import opening_drop_score as contrast
    assert contrast.report()==memory._read(contrast.ROOT/'results.json')
