import json
import numpy as np
import pytest
from scripts.continual import gap_bridge as bridge,turn_clock as clock,stamp_clock as stamp


def test_fit_unequal_spacing_and_unseen_frame():
    def position(t):
        return 10-9*t-240*t*t
    seq = [(1000*t,t,position(t)) for t in (-.048,0.,.032,.064)]
    assert np.isclose(bridge.fit(*(p[1:] for p in seq[:3])),-480)
    with pytest.raises(AssertionError):
        bridge.forecast(seq,-480.,[])
    altered = seq[:2]+[(32.,.032,None)]+seq[3:]
    a,b = (bridge.score({1:s},-480.)[0] for s in (seq,altered))
    assert a==b and abs(a['errors']['carry'])<1.e-10


def test_later_labels_only_change_later_predictions():
    seq = [(-33.,-.033,12.),(0.,0.,10.),(32.,.032,8.),(64.,.064,6.)]
    bad = seq[:-1]+[(64.,.064,4.)]
    a,b = (bridge.score({0:[],1:s,2:seq},-440.) for s in (seq,bad))
    assert a[1]['issued']==b[1]['issued']
    assert a[2]['issued']['accel']['carry']!=b[2]['issued']['accel']['carry']
    assert a[2]['issued']['accel']['frozen']==b[2]['issued']['accel']['frozen']


def test_timestamped_clock_and_missing_reversal():
    trio = [(t*1000,t,2+40*t-200*t*t) for t in (0,.03,.07)]
    assert np.isclose(clock.arrival(trio,-400.),200.)
    assert clock.arrival(trio,1.) is None
    assert stamp.predictions(130.,200.,55.,45.)['startup']==145.
    assert 'decision' not in clock.run({4:trio},-400.)[0]


def test_real_timings_are_optical_only():
    d = json.loads((clock.ROOT/'results.json').read_bytes())
    assert len(d['rows']['desk'])==8
    assert all('collision' not in r for r in d['rows']['desk'])
    for i in ('1094','1096'):
        rows = json.loads((stamp.ROOT/'results.json').read_bytes())['rows'][i]
        assert len(rows)==32
        assert stamp.stats(rows)['checks']['startup_player']['passed']
