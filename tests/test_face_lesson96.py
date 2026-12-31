import numpy as np
import pytest

from scripts.continual import face_lesson96 as motor, face_lesson96_bank as bank
from scripts.continual import face_lesson96_screen as screen


def test_clock_and_dimensions():
    d=bank.create(2096002,2,2)
    assert np.all((d.lens[...,0]==0)|(d.lens[...,1]+.00481<=np.arange(bank.N)/30.))
    d.lens[0,0,0,0]=30
    with pytest.raises(ValueError):
        bank.run(d,np.zeros(motor.W))


def test_dimensions_and_restore():
    a=motor.Skill(np.zeros(motor.W))
    for bad in ([0]*8,[0]*9+[.5],[np.nan]*10):
        with pytest.raises(ValueError):
            a.restore(bad)
    a.restore([.2]*9+[8])
    assert a.save()==[.2]*9+[8]


def test_reuses_motion_only_after_actual_optical_measurement():
    f=motor.Skill(np.ones(motor.W))
    a=f.start()
    first=[0.]*3
    def obs(t,yes,height):
        return a.read(.08,.12,height,t,yes,first,[4.,3.,5.],first,first)
    obs(.03,True,0.)
    obs(.05,False,.01)
    assert f.n==0
    obs(.07,True,.005)
    assert f.n==1 and sum(f.weights)>0
    saved=f.save()
    a=f.start()
    assert a.past==[0.]*9 and saved==a.memory.save()
    obs(.19,True,.01)
    assert f.n==1


def test_equal_first_offer_and_repeatable_dense_cost():
    d=bank.create(2096003,5,2,1.,True)
    w=np.linspace(-1.,1.,motor.W)
    a,tape,mem=bank.run(d,w,trace=True)
    np.testing.assert_array_equal(a,bank.run(d,w))
    np.testing.assert_array_equal(a[:,:,0],bank.run(d,w,"reset")[:,:,0])
    assert mem[...,-1].max()>0 and np.max(abs(tape[...,23:]))<=8


def test_no_credit_from_a_single_room_gain():
    a,b=np.zeros((2,3,15)),np.zeros((2,3,15))
    a[0,:,1]=2
    b[1,0,1]=2
    assert screen.compare(a,b)==dict(gains=3,losses=1,net=2,omit=-1)
