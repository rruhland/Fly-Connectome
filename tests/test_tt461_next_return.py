import numpy as np

from scripts.experimental import tt461_next_return as study


def test_later_motor_correction_cannot_change_a_playable_opening(monkeypatch):
    class Base:
        home=np.zeros(5)
        def predict(self, key):
            return np.ones(5)*.1
    monkeypatch.setattr(study.carried, "Player", lambda model:Base())
    motor=study.Later({},lambda key:np.ones(5)*.3)
    key=np.zeros(21)
    motor.notice([{"kind":"legal_return","side":1}])
    motor.notice([{"kind":"legal_return","side":-1}])
    assert np.allclose(motor.predict(key),.1)
    assert not motor.approaches
    motor.notice([{"kind":"legal_return","side":1}])
    for _ in range(10):
        assert np.allclose(motor.predict(key),.4)
    assert np.allclose(motor.predict(key),.1) and motor.changes==1
