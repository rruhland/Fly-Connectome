from pathlib import Path
import json
import sys
import numpy as np
import pytest

from scripts.continual import blade_roll,level_view,roll_grip


EXAMPLE = Path('artifacts/cl1143_held_view/examples/side-3.png')


def history(angle):
    rows = []
    for i in range(-7,8):
        t = i*.03
        y = 4600*max(0,t)**2
        x = 312+max(t,0)*38-y*np.tan(np.radians(angle))
        rows.append(dict(gate=dict(stamp=t,read=t+.01),face=(320.,380.,70.),ball=(x,60+y,20.)))
    return rows


def test_no_cue_preserves_unmodified_image_and_skips_bias():
    x = blade_roll.Memory('adapt',n=3,bias=4.)
    d = x.start(None,[],0.)
    assert d['angle']==0. and d['pred'] is None
    x.learn(d,history(6.))
    assert x.n==3 and x.bias==4.


def test_pose_compensation_and_delayed_bias_in_unclipped_coordinates():
    raw = dict(angle=18.)
    q = [90.,2.,-4.,1.,30.]
    x = blade_roll.Memory('adapt')
    d = x.start(raw,q,2.)
    assert d==dict(pred=17.,angle=15.)
    assert x.learn(d,[]) is None and not x.n
    x.learn(d,history(-4.))
    assert x.bias==pytest.approx(-6.)
    assert d['angle']==15.
    next_d = x.start(raw,q,2.)
    assert next_d['angle']==pytest.approx(11.)
    x.learn(next_d,history(2.))
    assert x.n==2 and x.bias==pytest.approx(-5.)
    for mode,pred in [('blade',18.),('pitch',17.)]:
        fixed = blade_roll.Memory(mode)
        a = fixed.start(raw,q,2.)
        fixed.learn(a,history(8.))
        assert a['pred']==pred and fixed.bias==0. and not fixed.n


def test_preview_preserves_warnings_and_data():
    frame, = level_view.held_view.images(EXAMPLE)
    original = frame.copy()
    r = level_view.preview([frame])
    assert -11.<r['observed']<-10. and r['applied']==r['observed']
    assert r['original']['counts']['aligned']==0
    assert r['preview']['counts']['aligned']==1
    assert r['preview']['hints'] and not r['preview']['counts']['stable']
    np.testing.assert_array_equal(frame,original)


def test_preview_uses_first_capture_only_and_bounds_memory():
    frame, = level_view.held_view.images(EXAMPLE)
    assert level_view.preview([np.zeros_like(frame),frame])['preview'] is None
    assert level_view.preview([frame]*6)['preview']['counts']['duplicates']==5
    with pytest.raises(ValueError):
        level_view.preview([frame]*11)
    with pytest.raises(ValueError):
        level_view.preview([])


def test_report_wrist_is_separate(monkeypatch,capsys):
    monkeypatch.setattr(sys,'argv',['level_view',str(EXAMPLE),'--wrist',str(EXAMPLE),'--json'])
    level_view.main()
    output = json.loads(capsys.readouterr().out)
    assert output['notice']==level_view.NOTICE
    assert output['wrist']['counts']['total']==1
    assert output['original']['counts']['total']==1


def test_schedule_changes_external_roll_and_grip_independently():
    for g in range(4):
        offers = list(roll_grip.offers(g))
        angles = [o[0][2] for o in offers]
        rolls = [roll_grip.shift(g,j) for j in range(9)]
        for values,indices in [(angles,[4,7]),(rolls,[2,6])]:
            assert [i for i in range(1,9) if values[i]!=values[i-1]]==indices
            assert values[0]==values[-1]
        assert offers[8][0][1] is None
