from copy import deepcopy
import numpy as np

from scripts.experimental import tt194_within_rally as lesson


def test_repeat_requires_effect_across_games_not_one_long_outlier():
    assert not lesson.qualify([25, 0, 0, 0, 0, 0, 0, 0])
    assert lesson.qualify([4, 3, 2, -1, 0, 0, 0, 0])
    assert lesson.qualify([-4, -3, -2, 1, 0, 0, 0, 0])
    assert not lesson.qualify([5, 5, 5, -1, -1, -1, 0, 0])
    assert not lesson.qualify([7, 7, 7])


def test_launch_legal_bounce_is_not_an_own_return():
    e=lambda k,side=1:dict(kind=k,side=side)
    events=[e('legal_return'),e('legal_return',-1),e('legal_return'),e('bounce'),
            e('legal_return',-1),e('legal_return'),e('legal_return',-1),e('legal_return')]
    assert len(lesson.legal_own(events))==3


def test_only_exact_native_arrivals_and_record_real_opponent_answer():
    seen=[{} for _ in range(3)]
    receive=dict(leg=3,far_contact=dict(step=2,p=[1.,2.,3.]),
             near_bounce=dict(velocity=[-1.,3.,4.]),near_contact=dict(step=4),near_landed=False)
    a=dict(placements=dict(delivered=seen+[receive]),actions=np.zeros((9,6)).tolist())
    b=deepcopy(a)
    b['actions'][2][4]=.15
    b['placements']['delivered'][3]['near_landed']=True
    b['placements']['delivered'].append(dict(leg=4))
    r=lesson.common(dict(restore=a,retain=b))
    assert len(r)==1 and r[0]['changed_commands'] and not r[0]['restore'] and r[0]['retain']
    assert r[0]['actual_opponent_answered']==[False,True]
    b['placements']['delivered'][3]['near_bounce']['velocity'][0]+=.00001
    assert lesson.common(dict(restore=a,retain=b))==[]
