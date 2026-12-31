"""CL2023. Public feedback -> actuator estimate and neighboring rate coefficients."""
import numpy as np
from . import body_mirror as motion, speed_curve_memory as rates


class Response:
    def __init__(self,weights):
        self.arm=motion.Curve(weights,split=True,strength=64.)
        self.valid=0

    def observe(self,clock,observed,sent,received):
        """Pitch counts relative to Ready. The final receipt has no measured interval."""
        clock,observed,sent,received=map(np.asarray,(clock,observed,sent,received))
        n=len(clock)
        if (n<2 or clock.shape!=(n,) or sent.shape!=(n-1,) or
                received.shape!=(n-1,3) or observed.shape!=(n,3) or
                not all(np.isfinite(v).all() for v in (clock,observed,sent,received))
                or np.any(np.diff(clock)<=0.) or np.any(observed[0])
                or np.any(sent<clock[:-1]) or np.any(sent>=clock[1:])):
            raise ValueError("invalid receipt history")
        if not np.any(received):
            return
        episode=motion.Response(self.arm,motion.ZERO,clock[0])
        for at,ref,q,t in zip(sent,received,observed[1:],clock[1:],strict=True):
            episode.acknowledge(ref,at)
            episode.feedback(q,t)
        self.valid+=1


def neighbors(state,prior,gains):
    """Alter transfer along axes on which the earlier motor was trained."""
    z=np.array(state,float)
    if z.shape!=(4,) or not np.isfinite(z).all():
        raise ValueError("invalid public feedback")
    directions=np.array([[0.,0.,0.],[-.04,0.,0.],[.04,0.,0.],[0.,0.,-.85],[0.,0.,.85],
                         [-.05,0.,.85],[.05,0.,-.85],[.02,.035,0.],[-.02,-.035,0.]])
    x=np.tile(z,(len(directions),1))
    x[:,:3]+=directions
    w=prior+rates.features(x)@gains
    w[0]=prior+rates.features(z)[0]@gains
    return w


def choose(values):
    """Compare common practice outcomes. Keep original on a tie."""
    power,strict,near,cost=np.moveaxis(values,-1,0)
    loss=((power[0:1]>0)&(power==0))*.6+((power[0:1]>=2)&(power<2))*.6
    value=.55*power+.45*strict+.25*near+.45*(power>0)+.32*(power>=2)-loss-cost
    gain=np.mean(value-value[:1],axis=1)
    return int(np.argmax(gain)),gain
