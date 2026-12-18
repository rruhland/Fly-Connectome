import numpy as np
import pytest
from scripts.continual import relative_drive as response,wrist_exchange as early,write_guard as guard


def test_same_sample_registers_motion_and_no_write_tick_encoder():
    readings = []
    def step(x,q):
        readings.append(q.copy())
        return np.zeros(5)
    a = early.Earlier(step)
    for t in range(14):
        a.step(np.ones(6) if t>=6 and not t%2 else None,np.full(5,t))
    assert [q[0] for q in readings]==[0,0,1,1,3,3,5,5,7,7,9,9,11]
    assert a.stop is None


def test_exchange_stops_permanently_on_stale_eyes():
    n = []
    def track(x,q):
        n.append(True)
        return np.zeros(5)
    motor = early.Earlier(track)
    for t in range(20):
        motor.step(np.ones(6) if t>=12 and t%2==0 else None,np.zeros(5))
    assert motor.stop==9 and len(n)==9


def test_scheduled_write_budget_is_limited_by_later_source():
    assert guard.slack(100,90,80,3,2)==5
    assert guard.slack(100,80,91,3,2)==4
    assert guard.slack(100,80,95,3,2)==0
    assert guard.slack(100,100,60,3,2)==-5
    with pytest.raises(ValueError):
        guard.slack(0,0,0,0,-1)


def test_joint_response_requires_supported_moves_and_preserves_sign():
    h = response.Detector()
    q = np.zeros(5)
    d = np.array([0.,4.,0.,0.,-4.])
    r = np.array([0.,1.,0.,0.,-3.])
    for j in range(2):
        h.observe(q)
        h.issue(np.zeros(5))
        h.observe(q)
        h.issue(d*response.sensor.UNIT)
        q += r*response.sensor.UNIT
        status = h.observe(q)
        assert status==(None if not j else True)
        h.issue(np.zeros(5))
    assert h.n.tolist()==[2,2]
    np.testing.assert_allclose(h.num/h.den,[.25,.75])


def test_running_steps_do_not_count_as_isolated_evidence():
    h = response.Detector()
    for j in range(8):
        assert h.observe(np.full(5,j*response.sensor.UNIT)) is None
        h.issue(np.full(5,(4 if j%2 else 0)*response.sensor.UNIT))
    assert not h.n.any()


def test_response_switch_uses_only_proximal_coefficients_and_restores_prior(monkeypatch):
    from scripts.continual import conditional_drive as job
    player = object.__new__(job.Player)
    frozen = np.arange(5.)
    player.model = frozen
    player.local = frozen+10
    def read(self,q):
        return self.model.copy()
    monkeypatch.setattr(job.study.snapshot.reciprocal.Player,'read',read)
    for enabled in (False,True,False):
        player.enabled = enabled
        result = player.read(np.zeros(5))
        np.testing.assert_equal(result,[0,11,12,3,4] if enabled else np.arange(5.))
        assert player.model is frozen
