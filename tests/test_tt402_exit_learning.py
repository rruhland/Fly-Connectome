import numpy as np

from scripts.experimental import tt402_exit_learning as e, tt402_exit_fit as f


BODY=np.array([.2,-1.6,1.06,0.,-1.,0.])


def test_only_the_optical_near_and_closing_place_is_active():
    assert e.cue(None,BODY,BODY)[0]==0.
    a=np.array([.22,-1.54,1.07,.06,-3.,.1])
    assert e.cue(a,BODY,BODY)[0]>.9
    far=a.copy();far[1]+=.7
    assert e.cue(far,BODY,BODY)[0]==0.
    back=a.copy();back[4]*=-1.
    assert e.cue(back,BODY,BODY)[0]==0.


def test_continuity_in_observed_gap_and_normal_sign_convention():
    a=np.array([.22,-1.28,1.07,.06,-3.,.1]);n=BODY.copy();n[3:]*=-1
    q=e.cue(a,BODY,BODY)[0]
    assert 0.<q<1.
    np.testing.assert_equal(q,e.cue(a,n,n)[0])
    b=a.copy();b[1]+=.001
    assert .0<q-e.cue(b,BODY,BODY)[0]<.025


def test_optically_measured_outgoing_does_not_need_native_time_or_contact():
    xyz=[None]*12; v=np.array([-.23,3.2,1.81])
    for j in range(3,9):
        sec=(j-3)*2*e.DT
        xyz[j]=(np.array([.23,-1.48,1.02])+sec*v+np.array([0,0,-4.905*sec**2])).tolist()
    departure=f.stereo_departure(xyz,3,5)
    np.testing.assert_allclose(departure['velocity'],v,atol=1e-12)


def test_unsustained_stereo_no_departure():
    data=[None]*12;data[3]=[.23,-1.40,1.02];data[4]=[.19,-1.44,1.01];data[5]=[.16,-1.45,1.0]
    assert f.stereo_departure(data,3,5) is None
