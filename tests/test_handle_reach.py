import numpy as np
import pytest

from scripts.continual import handle_reach as motor, handle_reach_score as score


def views():
    for i,(v,y,z) in enumerate([(-1.,0.,.08),(.9,.010,.056),(.8,.018,.087)]):
        yield .2+.032*i, True, [dict(t=.68+.032*i,y=y,z=z,vz=v)]


def test_causal_pair():
    rows = list(views())
    assert motor.read_arc(rows[:2]) is None
    assert motor.read_arc(rows[1:]) is None
    idx,y,h = motor.read_arc(rows)
    assert idx==2 and .06<y<.09 and 3<h<7
    assert (idx,y,h)==motor.read_arc([*rows, (1.,True,[{}])])
    with pytest.raises(ValueError):
        motor.read_arc([rows[0],rows[0]])


def test_age_and_displacement():
    trace = [dict(started=active, stopped=False,obs=dict(now=t,samples=marks))
             for t,active,marks in views()]
    assert list(score.sensor(trace,0.,.150,'raw')) == list(views())
    marks = list(score.sensor(trace,.2,.15,'raw'))
    assert marks[0][2][0]['y']==0.
    assert marks[-1][2][0]['y']==pytest.approx(.018+.2*(.244-.04-.15))


def test_guard_limits_and_expiry():
    u = np.zeros((32,5),int)
    u[:,1:4] = [19,-17,6]
    w = score.policies(motor.RIGID)
    for a in (None,(3,.05,8.)):
        assert (motor.steer(w,u,u[0,1:4],18,a)==u).all()
    v = score.menu(u,u[0,1:4],10,(3,.08,6.))
    assert (v[:,:3]==u[:3]).all() and (v[:,10:]==v[:,9:10]).all()
    assert np.max(abs(v))<=34 and np.max(abs(v-u))<=34
    assert np.max(abs(np.diff(v,axis=1)))<=8
    assert (v[:,:,::4]==u[:,::4]).all()


def test_combined_response_preserves_asymmetric_term():
    w = score.policies(np.arange(9.))
    np.testing.assert_array_equal(w[2,3:6],w[3,3:6])
    u = np.zeros((12,5),int)
    a,b = [motor.steer(w,u,u[0,1:4],12,(2,y,4.)) for y in (-.090,.090)]
    np.testing.assert_array_equal(a[2],b[3])
    np.testing.assert_array_equal(b[2],a[3])


def test_camera_displacement_veto():
    good = dict(actual=dict(lost=[0,0,0]),both=[1,1,2])
    assert score.accepted(dict(panel=dict(raw=good)))
    bad = dict(good,actual=dict(lost=[0,0,1]))
    assert not score.accepted(dict(panel=dict(raw=good,minus=bad)))
