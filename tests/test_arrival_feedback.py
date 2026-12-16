import numpy as np
from scripts.continual import arrival_feedback as motor,arrival_feedback_score as audit


def test_causal_lag_from_changing_references():
    r = np.arange(25)[:,None]*np.full((1,5),.04)
    for delay in (1,4):
        m = motor.Lag()
        for j,ref in enumerate(r):
            lag = m.observe(r[max(0,j-delay)],ref)
        assert abs(lag-delay)<.01


def test_change_request_after_first_command():
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    m = motor.Servo('online',limits)
    p = np.zeros(5)
    u,_ = m.step(p,p,p+1,p,5)
    assert np.all(u==.8)
    new,_ = m.step(p,.1*u,p-1,p,4)
    assert np.all(new==-.8)


def test_reissue_arrival():
    assert audit.report()==audit._read(audit.ROOT/'results.json')


def test_reissue_repeat():
    from scripts.continual import arrival_repeat_score as repeat
    assert repeat.report()==repeat._read(repeat.ROOT/'results.json')
