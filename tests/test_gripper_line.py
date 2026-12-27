import gzip
import json

import numpy as np
import pytest

from scripts.continual import gripper_line as line, gripper_line_images as images,new_desk as scene


def mark(t,y,x=100):
    return dict(stamp=t,mark=[x,y,20],extent=22)


def test_current_stamps_and_line():
    held = [100,140,20]
    prev = [mark(0.,140),mark(.035,150)]
    t = .071
    def passes(x,read):
        return line.accept(line.check(x,prev,held,0.,read),True)
    assert passes(mark(t,161),.09)
    assert not passes(mark(t,161,115),.09)
    assert not passes(mark(t,152),.09)
    assert not passes(mark(t,161),.07)
    assert not passes(mark(t,161),.14)
    assert not passes(mark(.035,190),.075)
    assert not line.accept(None,False)


def test_held_and_history():
    assert line.pause([dict(genuine=mark(j/30,140)) for j in range(3)]) is None
    x = [240,240,20]
    bank = [(line.features(x),.1)]
    assert line.line(None,[],bank,'carry') is None
    assert line.line(x,[],bank,'carry')==pytest.approx(.1/1.35)
    assert line.line(x,[],bank,'local')==0.
    assert line.line(x,[mark(.06,280,250)],[],'local')==pytest.approx(.125)


def test_displacement_is_in_side_coordinates():
    s,f = scene.install(0,0),scene.release(0,0,1)
    w = images.Wrist(s,f)
    a = scene.Render(s,f)
    t = a.stamps()[-1]
    wrist,_ = w.timing(t-w.delta)
    side,_ = a.timing(t)
    assert 0<w.delta<1/30 and max(wrist)<max(side)
    np.testing.assert_allclose(w.centers(wrist,'near')-w.centers(wrist,'far'),
                               a.centers(wrist,'near')-a.centers(wrist,'far'),atol=1.e-12)


def test_grade_all_rows():
    d = json.loads(gzip.decompress((line.ROOT/'results.json.gz').read_bytes()))
    assert all(line.util.digest(k)==h for k,h in d['pins'].items())
    for k,rows in d['data'].items():
        assert len(rows)==240 and line.summarize(rows)==d['stats'][k]
    a = d['stats']['carry']
    assert a['clears'] and not a['negative'] and not a['waits']
    assert a['isolated']==6 and a['count']==10
    assert a==d['stats']['local']
    assert not d['stats']['carry-streak']['clears']
