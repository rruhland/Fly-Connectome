import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import grant_clock as clock, grant_clock_score as score
from scripts.continual import grant_clock_motion as motion, grant_clock_band as band


def saved(path):
    raw = path.read_bytes()
    result = json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)
    for p,digest in result['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    return result


def test_grant_cannot_wait_or_see_filtered_marks():
    p = clock.Position
    first = p(-10,0,10.,True)
    bad = p(20,33,7.,False)
    late = p(49,67,5.,True)
    assert clock.opening([bad, late]) is None
    assert clock.opening([first, bad, late]) == first
    assert clock.followup([first, bad, late]) is None
    assert clock.followup([first, bad, p(30,33,6.,True),late]).gap == 6.
    with pytest.raises(ValueError):
        clock.times(first,bad)
    with pytest.raises(ValueError):
        clock.times(first,late)
    with pytest.raises(ValueError):
        p(1,0,10.,True)
    assert not score.accepted(1.45) and not score.accepted(.65)
    assert score.accepted(1.449)


def test_paired_fall_and_return_times():
    g = clock.G
    dt = .032
    h = 9.
    gap = h-g*dt*(.065+dt/2)/.02
    a = clock.Position(-12,0,h,True)
    b = clock.Position(20,33,gap,True)
    x,y = clock.times(a)
    assert clock.times(a,b)==pytest.approx((x,y))
    duration = (x-a.stamp)/1000
    assert g*duration*(.065+duration/2) == pytest.approx(.02*(h-2))
    assert y-x == pytest.approx(1100*(.065+duration))


def test_ignore_rejected_coordinates_during_learning():
    def run(gap):
        p = clock.Position
        points = [p(-10,0,10.,True), p(20,33,gap,False), p(50,67,3.,True),
                  p(80,100,6.,True), p(110,133,2.,True), p(140,166,5.,True)]
        assert clock.labels(points[:-1]) == (50,None)
        now = clock.Clock()
        before = now.predict(points[0])
        now.finish(points[0],None,points)
        assert before[1]['carry']==before[1]['frozen']
        after = now.predict(points[0])
        for row,y in zip(after,[50,110],strict=True):
            assert row['carry']==pytest.approx(y)
            assert row['updated']==row['carry']
            assert row['wrong']+row['carry']==pytest.approx(2*row['frozen'])
        return after
    assert run(-1.)==run(3.)


def test_order_and_observation_masks():
    d = saved(score.ARCHIVE)
    checks = score.predictions([score.desk({})])
    assert json.loads(json.dumps(checks))==d['rows']['desk']
    assert [r['seed'] for r in checks if r['anchor']['retained']==0]==[51,52,54,55,57,58]
    assert sum(r['anchor']['early_large'] for r in checks)==12
    assert checks[1]['retained'][1] is None
    assert checks[2]['n']==[2,1]
    for name,rows in d['rows'].items():
        assert score.summary(rows,desk=name=='desk')==d['stats'][name]
        assert all(r['n']==[0,0] for r in rows if r['offer']==0 and 'n' in r)


def test_motion_cannot_learn_from_the_current_activation():
    d = saved(score.ARCHIVE)
    r = d['rows']['desk'][0]
    trace = ([0.,100.,200.],[0.,10.,30.])
    assert motion.measure(trace,0.)==dict(lift=0.,speed=None)
    assert motion.measure(trace,100.)==pytest.approx(dict(lift=10.,speed=150.))
    assert motion.measure(trace,-1.)==dict(lift=None,speed=None)
    pred = motion.predict(r,0,40,[trace],[])
    assert pred['frozen']['lift'] is None
    assert pred['prior']==pred['all']
    data = saved(motion.RESULT)
    assert sum(z['modes']['frozen']['within'] for z in data['simulation'].values())==75
    assert sum(z['modes']['frozen']['optimistic'] for z in data['simulation'].values())==3
    assert data['stats']['1-40']['lift']['matched']['frozen']['true']==4


def test_continuous_median_needs_intersections():
    # No interior sample, but the middle trajectory has its peak at a crossing.
    h = [([0.,2.],y) for y in ([0.,2.],[2.,0.],[-2.,-2.])]
    assert band.bounds(h,0.,2.,'lift') == [0.,1.]
    assert band.bounds(h,-1.,1.,'lift') is None
    assert band.bounds(h,0.,2.,'speed') is None
    assert band.classify([.5,1.],'lift') is None
    assert band.classify([1.,1.],'lift')
    assert not band.classify([50.,50.],'speed')
    assert band.classify([50.,51.],'speed') is None
    d = saved(band.RESULT)
    stats = d['stats']['lift']
    assert stats['center']['robust']==7
    assert stats['joint']['issued']==stats['joint']['robust']==1


def test_band_plot_is_current():
    from xml.etree import ElementTree
    from scripts.continual.grant_clock_plot import draw
    svg = draw(saved(band.RESULT))
    assert svg == (score.ROOT/'lift.svg').read_text()
    assert len(ElementTree.fromstring(svg).findall('.//{http://www.w3.org/2000/svg}circle'))==8
