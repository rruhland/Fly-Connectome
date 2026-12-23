import cv2
import numpy as np

from scripts.continual.bounce_edge_grip import black_face
from scripts.continual.bounce_reacquire import Reacquire


def test_grip_requires_red_tape_under_the_dark_ellipse():
    image = np.full((480,640,3),155,np.uint8)
    cv2.ellipse(image,(380,295),(69,21),8,0,360,(25,25,25),-1)
    assert black_face(image)[0] is None
    cv2.ellipse(image,(380,302),(69,21),8,0,360,(14,20,189),-1)
    cv2.ellipse(image,(380,295),(69,21),8,0,360,(25,25,25),-1)
    point,shape = black_face(image)
    np.testing.assert_allclose(point,[380,295],atol=3)
    assert abs(np.sqrt(np.linalg.eigvalsh(shape)[1])-69)<3


def test_real_rising_pair_required_before_resuming():
    wait = Reacquire()
    blade = [350,360,72]
    center = [0,0,1.]
    rows = []
    marks = []
    def see(t,z,x=354):
        rows.append(dict(stamp=t-.025,sampled=t,point=None if z is None else [0,0,z]))
        marks.append([blade,None if z is None else [x,280,17],None])
        return wait.regain(t,rows,marks,center,blade)
    assert see(1.,None) is False
    assert see(1.04,1.03) is False
    q,v = see(1.09,1.08)
    np.testing.assert_allclose(v,[0,0,1])
    assert wait.resumed==[1.09] and wait.since is None
    assert see(1.3,None) is False
    assert see(1.34,1.07) is False
    assert see(1.37,1.04) is False
    assert see(1.4,1.08,200) is False
    assert see(1.44,1.105) is None
    assert wait.resumed==[1.09]


def test_direct_camera_recovers_observed_turn_with_a_weak_table_rise():
    # A 20 Hz table lost three frames on the direct-camera drop. When
    # visible again it saw only 7 mm of rise across the top of the arc.
    blade = [385,342,67]
    times = [[t,t+.004] for t in (.138,.186,.234)]
    rows = [dict(stamp=t,sampled=s,point=None if z is None else [0,0,z])
            for t,s,z in [(.132,.167,None),(.180,.199,1.057),(.244,.267,1.064)]]
    marks = [[[382,340],None,[345,184,15]],[[378,330],[395,283,12],[343,161,26]],
             [[376,318],[400,278,14],[343,179,20]]]
    def run():
        wait = Reacquire(wrist_times=times)
        wait.since = .133
        return wait.regain(.267,rows,marks,[0,0,1.],blade)
    pos,vel = run()
    assert pos[2]==1.064 and -.3<vel[2]<-.1
    times[2] = times[1]
    assert run() is None
    times[2] = [.234,.238]
    marks[2][0][1] = 291
    assert run() is None
    marks[2][0][1] = 318
    marks[0][2][1] = 156
    assert run() is None
