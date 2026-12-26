from io import StringIO
import sys
import numpy as np
import pytest
from scripts.continual import arm_match as arm,response_spread as spread

DATA = """id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg
<svg/onload=bad>,0,1,0,0,0,0,0
<svg/onload=bad>,33,1,0,0,0.20,0,0
<svg/onload=bad>,66,1,0,0,0,0,0
"""


def test_report_turn_escape_and_split():
    r = arm.report(StringIO(DATA))
    assert r['turns']==1 and r['rows'][0]['turns'][0]['held']
    assert r['mae']['carry']==r['mae']['restart']==r['mae']['fresh']
    page = arm.page(r)
    assert '<svg/onload' not in page and '&lt;svg/onload=bad&gt;' in page
    assert '<script' not in page and page.count('<svg ')==3
    for h in (-1,1):
        with pytest.raises(ValueError):
            arm.report(StringIO(DATA),h)


def test_no_future():
    short = arm.report(StringIO(DATA))['rows'][0]
    more = arm.report(StringIO(DATA+'<svg/onload=bad>,100,3,4,5,4,3,1\n'))['rows'][0]
    for key in ('predicted','sim'):
        assert more[key][:-1]==short[key]
    for k in arm.MODES:
        assert more['errors'][k][:-1]==short['errors'][k]


def test_report_refuses_overwrite(tmp_path,monkeypatch):
    p = tmp_path/'record.csv'
    p.write_text(DATA)
    monkeypatch.setattr(sys,'argv',['arm_match',str(p),'--html',str(p)])
    with pytest.raises(SystemExit):
        arm.main()
    assert p.read_text()==DATA


def test_spread_clock_and_bounded_duration():
    u = np.ones((26,3))
    x = spread.features(u)
    assert x.shape==(26,3,8) and not x[:2].any() and not x[10:].any()
    np.testing.assert_array_equal(x[2:10,1],np.eye(8))
    before = arm.simulated(u)
    assert np.all(before[10:]==before[10])
    u[13:] *= -1
    np.testing.assert_array_equal(arm.simulated(u)[:13],before[:13])
    assert not spread.features(u)[14].any()


def test_spread_local():
    u = np.random.default_rng(77).normal(size=(20,3))
    params = spread.fit([(u,u*.5,u)],True)
    for j in range(3):
        assert not np.delete(params.reshape(3,8,3)[:,:,j],j,axis=0).any()
    p = spread.apply(params,u,u)
    np.testing.assert_allclose(p[:-1],spread.apply(params,u[:-1],u[:-1]))
