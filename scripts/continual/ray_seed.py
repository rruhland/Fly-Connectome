"""CL568. Use first bearing only, or use the first pair of stereo positions alone."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import first_position as early, plane_check_score as calibration
from .first_position import job,source,study,prior

ROOT = Path('artifacts/cl568_ray_seed')
ROLES = ('bearing','pair')


def seed(eye,first,p,q,dt):
    expected = 2*p-q+np.array([0.,0.,-9.81*dt**2])
    if eye is None:
        return expected
    ray = first-eye
    if ray@ray<1.e-8 or not np.isfinite(ray).all():
        raise ValueError('Invalid bearing')
    return eye+ray*((expected-eye)@ray)/(ray@ray)


class Initial:
    def __init__(self,flight,eye):
        self.flight,self.eye = flight,eye

    def update(self,tick,x,plane):
        hist = self.flight.recent
        if x is None or tick!=4 or len(hist)!=1 or hist[0][0]!=2:
            return self.flight.update(tick,x,plane)
        prev = hist[0][1]
        if x[5]-prev[5]>.65:
            return self.flight.update(tick,x,plane)
        dt = 2./60
        pos = seed(self.eye,prev[:3]-dt*prev[3:],prev[:3],x[:3],dt)
        hist.insert(0,(0,pos))
        result = self.flight.update(tick,x,plane)
        # This is a fit constraint used once. Retain only original positions.
        if self.flight.recent[0][0]==0:
            del self.flight.recent[0]
        return result


def transform(rig,survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = prior.transform(survey,'online',make,*args)
    camera = step.__self__.player.flight
    public = calibration.camera(source.prior.RIGS[('high','shifted').index(rig)])
    camera.flight = Initial(camera.flight,public.eye if role=='bearing' else None)
    return step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,ROLES,fn,(*extra,Path(__file__),Path(early.__file__),
            Path(prior.__file__),Path(prior.fit.__file__),Path(calibration.__file__),
            Path(calibration.plane.camera_replay.__file__)))
    def make(*args):
        return transform(prior.condition(i)[0],*args)
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=make,condition=prior.condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
