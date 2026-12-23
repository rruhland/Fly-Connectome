"""Reduced public observations from desk 62 and negative controls."""
import numpy as np
import pytest

from scripts.continual.bounce_reacquire import Reacquire
from scripts.continual.bounce_reacquire7 import Reacquire7


def trace(case,method=Reacquire7,*,edit=lambda r:None):
    rows = []
    marks = []
    times = []
    blade = [381,333,58]
    center = np.array([0.,0.,1.])
    if case==40:
        frames = [(88,100,None,None,None,335,None,None),
                  (151,168,None,None,None,331,None,None),
                  (199,235,389,260,94,None,190,[311,225,24]),
                  (248,268,395,247,116,None,239,[309,227,23])]
        ticks = [.100,.135,.168,.200,.235,.268]
    else:
        frames = [(38,67,381,320,18,348,None,None),
                  (86,101,None,None,None,348,68,[296,251,15]),
                  (134,167,389,292,62,345,164,[287,223,23]),
                  (182,200,392,295,57,337,164,[287,223,23])]
        ticks = [.101,.133,.167,.200,.233]
    frames = [list(f) for f in frames]
    edit(frames)
    method = method(wrist_times=times)
    for now in ticks:
        while frames and frames[0][1]/1000<=now:
            stamp,read,x,y,z,face,w,wrist = frames.pop(0)
            rows.append(dict(stamp=stamp/1000,sampled=read/1000,
                             point=None if z is None else center+[0.,0.,z*.001]))
            marks.append([None if face is None else [386,face],
                          None if x is None else [x,y,12],wrist])
            times.append(None if w is None else [w*.001,w*.001+.001])
        result = method.regain(now,rows,marks,center,blade)
        if result is not False:
            break
    return method,result


def test_two_blank_frames_then_late_pair():
    assert trace(40,Reacquire)[1] is None
    gap,(q,v) = trace(40)
    assert gap.holds==[.1,.135,.168,.2,.235] and gap.resumed==[.268]
    np.testing.assert_allclose(q,[0.,0.,1.116])
    np.testing.assert_allclose(v,[0.,0.,.022/.049])
    assert gap.since is None


@pytest.mark.parametrize("edit",[
    lambda rows:rows[-1].__setitem__(0,199),  # repeated frame
    lambda rows:rows[-1].__setitem__(4,89),   # falling without measured rise
    lambda rows:rows[-1].__setitem__(2,460),  # off the tip
    lambda rows:rows[-1].__setitem__(6,270),  # wrist in future
    lambda rows:rows[-1].__setitem__(6,145),  # stale
    lambda rows:rows[-1].__setitem__(7,None), # no face and no wrist
    lambda rows:rows[-1].__setitem__(5,265),  # close to the moving paddle
    lambda rows:rows[-2].__setitem__(2,52),   # glare on left
])
def test_no_new_stroke_without_fresh_evidence(edit):
    gap,result = trace(40,edit=edit)
    assert not gap.resumed and result is None


def test_single_sighting_cannot_restart_timeout():
    def delayed(frames):
        frames[-2][0] = 229
        frames.pop()
    gap,result = trace(40,edit=delayed)
    assert result is False and gap.since==.100
    assert gap.regain(.318,[],[],None,None) is None
    assert not gap.resumed


def test_late_processing_holds_without_a_new_stroke_then_needs_fresh_read():
    def delayed(frames):
        frames.pop()
    gap,result = trace(40,edit=delayed)
    assert result is False and gap.holds[-1]==.268 and not gap.resumed
    rows = [dict(stamp=.199,sampled=.235,point=[0,0,1.094]),
            dict(stamp=.248,sampled=.301,point=[0,0,1.116])]
    marks = [[None,[389,260,11],[311,225,24]],[None,[395,247,13],[309,227,23]]]
    gap.wrist_times = [[.190,.215],[.239,.264]]
    q,_ = gap.regain(.301,rows,marks,[0,0,1],[381,333,58])
    assert q[2]==1.116 and gap.resumed==[.301]


def test_visible_rise_then_measured_near_apex():
    assert trace(36,Reacquire)[1] is None
    gap,(q,v) = trace(36)
    assert gap.resumed==[.200]
    np.testing.assert_allclose(q,[0.,0.,1.057])
    np.testing.assert_allclose(v,[0.,0.,-.005/.048])


@pytest.mark.parametrize("edit",[
    lambda rows:rows[0].__setitem__(4,54),
    lambda rows:rows[1].__setitem__(7,None),
    lambda rows:rows[1].__setitem__(7,[296,227,15]),
    lambda rows:rows[1].__setitem__(6,164),
    lambda rows:rows[-1].__setitem__(5,330),
])
def test_apparent_paddle_only_rise_or_unconfirmed_turn(edit):
    gap,result = trace(36,edit=edit)
    assert not gap.resumed and result is None
