import numpy as np
import pytest

from scripts.continual.bounce_lateral7 import handle_direction,tip_side,Lateral


def view(t):
    gray = np.full((480,640),130,np.uint8)
    gray[298:309,219:266] = 35
    return dict(stamp=t,gray=gray,blade=(320,300),shape=np.diag([56**2,11**2]))


def test_direction_requires_three_distinct_consistent_settled_frames():
    data = [view(i) for i in range(5)]
    assert handle_direction(data)==1
    assert handle_direction(data[:1]*5)==0
    for row in data:
        row["gray"] = row["gray"][:,::-1]
    assert handle_direction(data)==-1
    assert handle_direction(data[:4]+[view(4)])==0
    assert tip_side(data[0]["gray"],[20,300],data[0]["shape"])==0
    assert handle_direction([dict(r,gray=np.maximum(r["gray"],r["gray"][:,::-1])) for r in data])==0


def returning(tip=1,*,mirror=False):
    tangent = np.zeros((6,5))
    tangent[2,1:4] = [-.21,-.33,-.24]
    tangent[3:5,1] = [.6,.8]
    controller = Lateral(tip,[320,330,58],tangent)
    samples,marks = [],[]
    for stamp,x,y in [(-.1,320,140),(-.05,320,151),(0.,320,181),(.05,320,231),
                      (.10,320,312),(.15,326,280),(.2,331,266)]:
        samples.append(dict(stamp=stamp,sampled=stamp+.010,point=[0.,0.,(330-y)*.001]))
        marks.append([[320,330],[640-x if mirror else x,y,12],None])
    return controller,samples,marks


@pytest.mark.parametrize("mirror",[False,True])
def test_return_steers_toward_handle_and_changes_only_horizontal_observation(mirror):
    c,rows,marks = returning(-1 if mirror else 1,mirror=mirror)
    packet = np.array([1.,2.,3.,4.,5.,6.,0.])
    c.observe(packet,.113,0.,rows[:-2],marks[:-2])
    assert not c.events
    c.observe(packet,.215,0.,rows,marks)
    assert packet[0]>1 and packet[1]>2 and packet[3]>4 and packet[4]>5
    assert list(packet[[2,5,6]])==[3.,6.,0.]
    step = c.trim(np.zeros(5),np.full(5,.08))
    assert step[0]==step[4]==0. and np.all(step[1:4]<0.)
    assert abs(step.sum()*.08)<=.0095+1.e-12
    c.observe(np.zeros(7),.24,0.,rows,marks)
    assert len(c.events)==1 and not c.trim(np.zeros(5),np.ones(5)).any()


@pytest.mark.parametrize("fault",["no_tip","old","missing","outlier","far","hidden","unread"])
def test_only_fresh_pairs_with_a_visible_return_can_steer(fault):
    c,rows,marks = returning(0 if fault=="no_tip" else 1)
    if fault=="missing":
        rows[-2]["point"] = None
    if fault=="outlier":
        marks[-1][1][0] = 365
    if fault=="far":
        marks[-1][1][0] = 380
    if fault=="hidden":
        for m in marks:
            m[0] = None
    if fault=="unread":
        rows[-1]["sampled"] = .25
    p = np.zeros(7)
    c.observe(p,.30 if fault=="old" else .22,0.,rows,marks)
    assert not p.any() and not c.events and c.delta==0.
