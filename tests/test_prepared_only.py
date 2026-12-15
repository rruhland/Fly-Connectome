from unittest.mock import patch
import numpy as np
from scripts.continual import prepared_only as run, prepared_only_score as score


def test_one_shot_preparation_and_no_carry_to_serve():
    motor = object.__new__(run.Motor)
    motor.game, motor.check = [[]], None
    motor.forecast = lambda x: x
    motor.value = lambda f,limits: np.zeros(10)
    with patch.object(run.job,'BASE',return_value='stock'), \
         patch.object(run.job.face,'motion',return_value=['alt']):
        def stroke(earned,height):
            motor.earned = earned
            return motor.motion(None,dict(x=[0.,height],ref=[]),[],None,0.)
        assert stroke(True,1.2)=='stock'
        motor.active = True
        assert stroke(True,1.2)=='alt'
        assert stroke(True,1.2)=='stock'
        motor.active = True
        assert stroke(True,1.04)=='stock'
        motor.active = True
        assert stroke(False,1.2)=='stock'
        assert stroke(True,1.2)=='stock'


def test_complete_reissue_and_decisions():
    result = score.report()
    assert result==score._read(run.ROOT/'results.json')
    for item in result['summary'].values():
        p = item['panels']['prepared']
        assert p['outcomes']['arm_fault']==len(p['scores'])==16
        assert 0<item['checks']['high']<=sum(v>0 for v in item['checks']['leads'])
        assert p['zeros']==item['panels']['stock']['zeros']
