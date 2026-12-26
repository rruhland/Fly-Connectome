import numpy as np

from scripts.continual import release_path as path,hand_release as hand,landing_credit as credit


def visible(second=2.,shift=0.):
    return [path.lens.Mark(t,t+18,h,x+shift) for t,(h,x) in enumerate((
        (11.,0.),(2.,-1.),(5.,0.),(3.,.5),(1.5,second),(3.,2.)),start=0)]


def marks(second=2.,shift=0.):
    return [path.lens.Mark(p.frame*40,p.frame*40+18,p.gap,p.dx) for p in visible(second,shift)]


def test_forecast_uses_only_earlier_complete_flights():
    result = path.forecast({1:marks(),2:marks()[:-1],3:marks(-1.),4:marks(4.)})
    assert [r['prior'] for r in result]==[0,1,1,2]
    assert result[0]['bets']==dict(zero=0.,latest=0.,mean=0.)
    assert result[1]['observed'] is None
    assert result[2]['bets']==dict(zero=0.,latest=3.,mean=3.)
    assert result[3]['bets']==dict(zero=0.,latest=0.,mean=1.5)
    assert result[3]['position_error']['mean']==2.5
    assert path.forecast({1:marks(),2:[],3:marks(5.)})[-1]['bets']==result[2]['bets']


def test_landing_credit_accounts_for_face_relative_error_and_confirmation():
    assert credit.correction(marks()[:-1],3.) is None
    assert credit.correction([],3.) is None
    assert np.isclose(credit.correction(marks(),3.),5./(.24*3))
    assert np.isclose(credit.correction(marks(shift=-5.),3.),0.)
    assert path.measure(marks())['approach']==-1
    assert path.measure(marks(shift=-5.))['drift_r']==3.


def test_release_has_independent_variation_and_only_changes_in_selected_rooms():
    for g in range(4):
        samples = [hand.launch(hand.FIRST+9*g+j) for j in range(8)]
        assert len({v for v,w in samples})==8
        for j,(v,w) in enumerate(samples):
            assert bool(v>0)==(g>=2 and 3<=j<=5)
            assert v*w[0]>0
            assert .036<abs(v)<.106
            assert 23<abs(w[0])<36
        assert len({a[0][2] for a in hand.offers(g)})==1
        assert hand.level(g,8) is None


def test_release_practice_has_no_future_ball_response_in_initial_estimate():
    from scripts.continual import drop_practice as train
    rng = np.random.default_rng(1345)
    r = train.prior.practice()[0]
    p = np.array(r['params'])
    for _ in range(32):
        case,level,ratio,opening,update = train.example(r,rng)
        np.testing.assert_array_equal(r['params'],p)
        assert set(np.flatnonzero(case['params']!=p)).issubset({116,119,138})
        assert ratio==.55 and .515<=level<=.745
        if update:
            assert update[0]>0
            assert np.isfinite(update[1])


def test_motor_parameters_preserve_limits_and_do_not_use_development_releases():
    import json
    from scripts.continual import drop_practice as train
    model = json.loads(train.MODEL.read_text())
    assert not set(model['training']).intersection(range(hand.FIRST,hand.FIRST+36))
    assert model['motor']['one']==model['motor']['pair']
    w = np.array([model['motor']['pair']])
    for r in train.prior.practice()[::4]:
        u = train.prior.act(r,w,.55,7.6,None)
        v = train.prior.act(r,w,.55,7.6,(4,8.,.65))
        np.testing.assert_array_equal(u[:,:4],v[:,:4])
        origin = np.array(r['params'][110:115])
        for q in (u,v):
            assert abs(q-origin).max()<=34 and abs(q).max()<=34
            assert abs(np.diff(q,axis=1,prepend=origin[None,None])).max()<=8


def test_intersection_recovers_a_bounce_between_camera_frames():
    from scripts.continual import arc_crossing as arc
    t = np.arange(-128,129,32)
    x = t-9
    z = 100+np.where(x<0,-1.15*x,1.05*x)-.004905*x*x
    result = arc.intersect(t,z)
    assert result['offset_ms']==9
    assert np.isclose(result['rise_mm'],1.05**2/.01962)
    assert arc.intersect(t[:5],z[:5]) is None
    assert arc.intersect(t[[0,1,2,6,7,8]],z[[0,1,2,6,7,8]]) is None
    assert arc.intersect(t,100+t-.004905*t*t) is None


def test_saved_session_uses_absolute_coordinates_and_rejects_repeated_drops(tmp_path):
    import gzip
    import json
    import pytest
    from pathlib import Path
    from scripts.continual import arc_crossing as arc,ready_report_score as prior
    folder = Path('artifacts/cl1346_weak_opening/vision/initial')
    with gzip.open(folder/'part-0.json.gz') as f:
        raw = prior.simulated(json.load(f)[0])
    sample = json.dumps(raw)
    (tmp_path/'1.json').write_text(sample)
    view = next(arc.session(tmp_path))['measurements']
    assert view['absolute'] and view['40']
    for row in raw['marks']:
        row[1] = None
    assert arc.native(raw)['absolute'] is None
    (tmp_path/'2.json').write_text(sample)
    with pytest.raises(ValueError):
        list(arc.session(tmp_path))
