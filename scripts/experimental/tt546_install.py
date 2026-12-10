"""Scoped ROI-camera adapters for the existing 30/60 Hz public optical interface."""
from contextlib import contextmanager
from unittest.mock import patch

from . import tt546_public_roi as ROI

V=ROI.V
FULL=V.Interleaved


class StockObserver(FULL):
    """One unchanged 30 Hz tracker; gaze still advances from each public control."""
    def __init__(self,rig,dt,wide):
        super().__init__(rig,dt,False)
        self.camera=ROI.Camera(wide,rig)

    def step(self,t,cam,q):
        self.camera.now=t*self.dt
        result=super().step(t,self.camera,q)
        self.camera.set_public(result[1],t*self.dt,self.base.eye.latest)
        return result


def observer(rig,dt,dense,wide):
    return ROI.Observer(rig,dt,wide) if dense else StockObserver(rig,dt,wide)


@contextmanager
def installed(*,enabled=True,wide=None):
    """Enter around an existing TT536/537-style caller, never a running other job.

    With enabled=False the original constructor and camera remain untouched.
    The yielded list exposes per-point capture/cold/reacquisition cost for audit.
    Direct MP.Vision loops can use ROI.Camera explicitly: set .now before the
    scheduled capture and .set_public(x,t*dt,eye.latest) after their own observed
    readout. This preserves caller-owned optical/checkpoint/history state.
    """
    created=[]
    if not enabled:
        yield created
        return
    def build(rig,dt,dense):
        camera=wide if wide is not None else V.M.WORLD[0][1][0]
        sense=observer(rig,dt,dense,camera);created.append(sense)
        return sense
    with patch.object(V,'Interleaved',build):yield created
