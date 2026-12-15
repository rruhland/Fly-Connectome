import numpy as np
from scripts.continual import color_score as score,ball_color as detector


def test_neutral_component():
    rgb = np.zeros((90,120,3),np.uint8)
    y,x = np.indices(rgb.shape[:2])
    rgb[(x-36)**2+(y-47)**2<=8**2] = 224
    rgb[8,12:75] = 255
    hit = detector.automatic(rgb)
    np.testing.assert_array_equal(hit.center,[36,47])
    assert hit.area==197 and detector.orange(rgb) is None
    assert detector.neutral(np.roll(rgb,-36,1)) is None
    assert detector.neutral(rgb//2) is None


def test_gaps_and_delay():
    s = [44.,20.,10.]
    t = [46.,20.,9.]
    assert score.matches(s,t)
    assert not score.matches(s,[46.,20.1,9.])
    assert not score.matches(s,[44.,20.,8.])
    m = score.metrics([(None,s),(s,None),(None,s),(s,t),(None,None)],1)
    assert m['delay']==2 and m['detected']==0 and m['matches']==1
    assert m['extra']==dict(leading=1,interior=1,trailing=0)
    assert m['gaps']==dict.fromkeys(score.GAPS,1)
    assert not score.pool([dict(m,seconds=0.)])['passes']


def test_color_records():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    assert r['advance'] and len(r['paths'])==16
