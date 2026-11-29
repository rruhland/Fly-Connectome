"""Direct early encoder-feedback servo toward the frozen learned paid endpoint."""
import numpy as np
from scipy.special import expit

from . import tt172_early_body as old
from .tt159_early_error_warning import basis

DT=1./60.
KP=6.
KD=.25
VELOCITY_EMA=.5


class Servo(old.Correction):
    def __init__(self, *, enabled,lower,upper,stride):
        super().__init__(enabled=enabled)
        with np.load(old.FIT) as saved:self.paid=saved['paid']
        self.lower=np.asarray(lower)[:5];self.upper=np.asarray(upper)[:5]
        self.max_rate=.8*np.asarray(stride)[:5]/DT
        self.previous_q=None;self.velocity=np.zeros(5)

    def apply(self,tick,x,q,reference,ordinary):
        if self.previous_q is not None:
            measured=(q[:5]-self.previous_q)/DT
            self.velocity=(1.-VELOCITY_EMA)*self.velocity+VELOCITY_EMA*measured
        self.previous_q=q[:5].copy()
        if tick%2==0 and x is not None and x[4]<-.9 and old.GATE-.28<x[1]<=old.GATE and not self.seen:
            self.seen=True
            z=np.r_[x,q[:5],reference[:5]-q[:5]]
            probability=float(expit(basis(z[None],self.mean,self.scale)@self.weights)[0])
            feature=np.r_[1.,np.clip((z-self.mean)/self.scale,-4.,4.)]
            predicted=feature@self.paid
            target=q[:5]+self.duration*predicted
            target=np.clip(target,q[:5]-self.duration*self.max_rate,q[:5]+self.duration*self.max_rate)
            target=np.clip(target,self.lower,self.upper)
            note=dict(tick=tick,ball=x.tolist(),q=q[:5].tolist(),lag=(reference[:5]-q[:5]).tolist(),
                warning=probability,alert=probability>=.5,acted=False,
                fitted_velocity=predicted.tolist(),raw_target=(q[:5]+self.duration*predicted).tolist(),
                target=target.tolist(),target_clipped=(target!=q[:5]+self.duration*predicted).tolist(),
                offset=(target-q[:5]).tolist())
            self.notes.append(note)
            if probability>=.5 and not self.attempted:
                self.attempted=True
                if self.enabled:
                    self.start=tick;self.origin=q[:5].copy();self.target=target
                    self.path_velocity=(target-self.origin)/self.duration;note['acted']=True
        output=np.asarray(ordinary).copy()
        if self.start is not None and self.handoff is None:
            age=tick-self.start
            if age>=old.WINDOW or (x is not None and (x[1]<=-.25 or x[4]>.9)):
                self.handoff=dict(tick=tick,age=age,q=q[:5].tolist(),
                    reason='window' if age>=old.WINDOW else 'observed phase')
            else:
                progress=(age+1)/old.WINDOW
                desired_q=self.origin+progress*(self.target-self.origin)
                requested_rate=(self.path_velocity+KP*(desired_q-q[:5])
                    +KD*(self.path_velocity-self.velocity))
                rate=np.clip(requested_rate,-self.max_rate,self.max_rate)
                proposed=reference[:5]+DT*rate
                output[:5]=np.clip(proposed,self.lower,self.upper)
                self.commands.append(dict(tick=tick,age=age,q=q[:5].tolist(),
                    measured_velocity=self.velocity.tolist(),path_q=desired_q.tolist(),
                    path_velocity=self.path_velocity.tolist(),target=self.target.tolist(),
                    reference=reference.tolist(),ordinary=np.asarray(ordinary).tolist(),issued=output.tolist(),
                    requested_rate=requested_rate.tolist(),rate=rate.tolist(),
                    rate_clipped=(rate!=requested_rate).tolist(),joint_clipped=(output[:5]!=proposed).tolist()))
        return output
