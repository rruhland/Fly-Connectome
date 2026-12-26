from copy import deepcopy
import json
import pytest

from scripts.continual import track_loss, reacquire_play, last_read, gap_lessons


def test_no_outage_before_activation_and_distinct_modes():
    point = dict(stamp=.090,ball=[10,10,20],face=[10,30,65])
    source = [(point,dict(stamp=.095,ball=[3,6,10]))]
    for kind in track_loss.ROLES:
        d = track_loss.Dropout(kind)
        assert list(d.filter(source))==source
        d.active = 0.
        out = list(d.filter(source))
        assert d.log==[dict(stamp=.09,face=True,ball=True)]
        if kind=='stall':
            assert not out
        else:
            assert out[0][0]==dict(point,**{kind:None}) and out[0][1]==source[0][1]
    assert point['face'] and point['ball']
    assert [track_loss.lost(t) for t in (.075,.145,.31,.38)]==[True,False,True,False]


def eye(factory=last_read.Eye):
    e = factory()
    for j in range(7):
        e.observe(dict(stamp=(j-6)*.032,ball=[200,100,20],face=[200,300,70],
                       final=True,now=(j-6)*.032),[300,130,21])
    assert e.accepted[0]==0.
    e.observe(dict(stamp=.032,ball=None,face=None,final=True,now=.04),None)
    return e


def packet(**kwargs):
    return dict(dict(stamp=.096,ball=[203,201,22],face=[200,300,70],
                     final=True,paired=True,active=True,now=.133),**kwargs)


@pytest.mark.parametrize('change',[dict(paired=False),dict(active=False),dict(ball=None),dict(stamp=.121),
                                   dict(ball=[203,201,40]),dict(ball=[203,510,20]),dict(final=False),dict(now=.120)])
def test_only_genuine_return_on_deadline(change):
    e = eye()
    assert e.observe(packet(**change),[301,120,20]) is None and not e.updates
    assert eye().observe(packet(),None) is None


def test_measured_position_only():
    e = eye()
    p = e.observe(packet(),[301,120,20])
    assert p['y']==.003 and p['z']==.099
    assert abs(p['vz']+.101/.096)<1.e-10
    assert not p['released'] and len(e.updates)==1
    assert eye(reacquire_play.Reacquire).observe(packet(now=.10),[301,120,20])


def test_feedback_only_after_release_and_only_on_missing_faces():
    marks = [dict(face=[100,120,75],gate=dict(read=0.,stamp=0.,verified=False)),
             dict(face=None,gate=dict(read=.1,stamp=.09,verified=True)),
             dict(face=None,gate=dict(read=.2,stamp=.2,verified=True)),
             dict(face=[99,110,74],gate=dict(read=.3,stamp=.3,verified=True))]
    original = deepcopy(marks)
    events = [dict(stamp=t-.1,target=None,estimate=dict(online=[11,12])) for t in (.2,.3)]
    out = gap_lessons.fill(marks,events,'online')
    assert marks==original and out[:2]==marks[:2] and out[3]==marks[3]
    assert out[2]['face']==[11,12,75]
    assert gap_lessons.fill([dict(m,gate=dict(m['gate'],verified=False)) for m in marks],events,'online')[2]['face'] is None
