from collections import deque
from types import SimpleNamespace
import numpy as np

from scripts.experimental.tt543_ephemeral_vision import command, fork_motor


class Motor:
    """Expose the same mutable corners as TT503 without loading a training bank."""

    def __init__(self):
        self.observed=SimpleNamespace(latched=False,
            sensor=SimpleNamespace(age=20,last=None,q=None))
        self.prior=SimpleNamespace(age=-1,tick=0,next=0,samples=deque(maxlen=7))
        self.heads={0:object(),1:object()}
        self.calls=0

    def command(self,x,q,ref,stride,lo,hi):
        n=0 if x is None else x[0]
        self.observed.latched|=n>0
        self.observed.sensor.age=0 if x is not None else self.observed.sensor.age+1
        self.observed.sensor.last=x
        self.observed.sensor.q=q
        self.prior.age+=n
        self.prior.tick+=1
        if self.observed.latched:self.prior.next+=1
        self.prior.samples.append(n)
        self.calls+=1
        return np.array([sum(self.prior.samples),self.prior.next,n+ref[0]])


def test_one_clock_branch_leaves_base_public_and_motor_histories_exact():
    live=Motor()
    q=np.zeros(6)
    ref=np.ones(6)
    args=(q,ref,1.,-4.,4.)
    inherited=np.array([0.,0.,1.])
    result,base=command(live,[0.],[2.],True,*args)
    assert np.array_equal(result,[2.,1.,3.])
    assert np.array_equal(base,inherited)
    assert live.calls==1
    assert list(live.prior.samples)==[0.]
    assert live.prior.tick==1 and live.prior.next==0 and live.prior.age==-1
    assert not live.observed.latched
    assert live.observed.sensor.last==[0.]
    z,orig=command(live,[0.],None,False,*args)
    assert np.array_equal(z,orig) and np.array_equal(z,inherited)


def test_only_immutable_maps_are_shared_by_motor_fork():
    actor=Motor()
    b=fork_motor(actor)
    assert b.heads is actor.heads
    assert b.observed.sensor is not actor.observed.sensor
    assert b.prior.samples is not actor.prior.samples
    assert b.prior is not actor.prior
