"""A short reusable encoder calibration for normalized SO-101 joint increments.

For the simulated ready posture and a pre-serve period of at least 18 ticks.
The base policy consumes the estimated reference; the caller must never pass
physical command multipliers, applied motor signals or measured ball state.
"""
import numpy as np


class PulseCalibration:
    def __init__(self,reference_motion=None):
        self.reference_motion = None
        if reference_motion is not None:
            self.remember(reference_motion)

    def remember(self,motion):
        v = np.array(motion,dtype=float,copy=True)
        if v.shape!=(5,) or not np.isfinite(v).all() or np.any(abs(v)<1.e-6):
            raise ValueError('Need a measurable displacement for each active joint')
        self.reference_motion = v

    def begin(self,ready,limits):
        self.ref = np.array(ready,dtype=float,copy=True)
        self.stride,self.low,self.high = limits
        self.tick = 0
        self.estimate = np.ones(5)

    def command(self,request,q):
        t = self.tick
        if t==5:
            self.initial = np.array(q[:5],copy=True)
        if t==8:
            self.motion = np.subtract(q[:5],self.initial)
        if t==18:
            if self.reference_motion is None:
                self.remember(self.motion)
            self.estimate = np.clip(self.motion/self.reference_motion,.5,1.5)
        if t<18:
            scale = .18*(int(5<=t<8)-int(8<=t<11))
            issued = scale*np.array([1.,1.,1.,-1.,1.,0.])
        else:
            issued = np.r_[np.clip(request[:5]*(1/self.estimate),-.8,.8),request[5]]
        expected = np.r_[np.clip(issued[:5]*self.estimate,-.8,.8),issued[5]]
        self.ref = np.clip(self.ref+self.stride*expected,self.low,self.high)
        self.tick += 1
        return issued


class CalibratedPlayer:
    """Attach to an OnlinePlayer. Keep the same instance across serves."""

    def __init__(self,player,reference_motion=None):
        self.player = player
        self.calibration = PulseCalibration(reference_motion)

    def begin_point(self,ready):
        self.player.begin_point()
        self.calibration.begin(ready,self.player.motor.limits)

    def step(self,optical,q):
        u = self.player.step(optical,q,self.calibration.ref)
        if self.calibration.tick<18 and (self.player.waiting or self.player.move is not None):
            raise RuntimeError('Calibration requires 18 idle controls after launch')
        return self.calibration.command(u,q)

    def on_return(self,side):
        return self.player.on_return(side)

    def on_arm_failure(self):
        return self.player.on_arm_failure()

    def checkpoint(self):
        motion = self.calibration.reference_motion
        return dict(player=self.player.checkpoint(),motion=None if motion is None else motion.tolist())
