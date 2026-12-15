import numpy as np
from scripts.continual import drive_recall_score as s


def test_private_outcomes_never_affect_online_actions():
    a,b,c,d = [s.load(set(),k)[0] for k in range(4)]
    practice,test = s.combine(a,b),s.combine(c,d)
    for role in ('online','wins','faults','cold'):
        choices = s.play(role,practice,test)
        stress = ~test['survived']
        i = np.arange(len(choices))
        stress[i,choices,4] = test['survived'][i,choices,4]
        corrupted = dict(test,survived=stress)
        np.testing.assert_array_equal(choices,s.play(role,practice,corrupted))


def test_motor_recall_coverage_and_nonpromotion():
    z = s.report()
    assert z==s._read(s.ROOT/'results.json')
    assert z['criteria']==dict(coverage=True,advance=[],update=False)
    assert z['groups']['both']['all_nine']['any']['total']==11
    assert z['choices']['reset']==z['choices']['frozen']
