import numpy as np

from scripts.continual.bounce_opening import descending, drive


def test_opening_requires_two_recent_independent_descents():
    rows = [[None,[100,80,16],[300,60,24]],[None,[101,96,16],[300,80,24]]]
    samples = [dict(stamp=.1),dict(stamp=.15)]
    wrist = [(.1,.12),(.15,.17)]
    assert descending(rows,samples,wrist,.18)
    assert not descending(rows,samples,wrist,.16)
    assert not descending(rows,samples,wrist,.25)
    assert not descending(rows,samples,wrist[1:]*2,.18)
    for i in (1,2):
        last = rows[1].copy()
        last[i] = rows[0][i]
        assert not descending([rows[0],last],samples,wrist,.18)
        last[i] = None
        assert not descending([rows[0],last],samples,wrist,.18)


def test_drive_only_scales_existing_upward_axes():
    a = np.array([.1,-.35,.1,-.25,.2])
    stride = np.radians(np.full(5,5.))
    np.testing.assert_allclose(drive(a,stride,np.array([-1.,-1.,-1.])),[.1,-.6,.1,-.5,.2])
    np.testing.assert_array_equal(drive(a,stride,np.ones(3)),a)
    np.testing.assert_array_equal(drive(a*0,stride,-np.ones(3)),a*0)


def test_offset_wrist_with_two_exposure_gap_and_oblique_motion():
    samples = [dict(stamp=.100),dict(stamp=.148)]
    wrist = [(.073,.091),(.169,.184)]
    for x,y,r in [(310,70,24),(200,120,15),(440,98,30)]:
        rows = [[None,[422,120,17],[x,y,r]],[None,[424,128,17],[x+.46*r,y+.34*r,r]]]
        assert not descending(rows,samples,wrist,.19)
        assert descending(rows,samples,wrist,.19,relative=True)
        assert not descending(rows,samples,[wrist[1]]*2,.19,relative=True)
        assert not descending(rows,samples,[None,wrist[1]],.19,relative=True)
        rows[1][2][1] = y
        assert not descending(rows,samples,wrist,.19,relative=True)
