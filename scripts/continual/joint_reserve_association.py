"""CL2020. Map observed prior response to one learned local rate correction."""
import numpy as np

from . import joint_reserve as motor


def anchor(reading):
    """The three lag contrasts and a first optical response from accepted evidence."""
    if reading is None or reading.lag is None or not reading.arcs[0][2]:
        return None
    arc = reading.arcs[0]
    body = np.array([*reading.lag,arc[4],arc[5]],dtype=float)
    if body.shape!=(5,) or not np.isfinite(body).all():
        raise ValueError("Invalid body response")
    return body


def features(state, body):
    # Scale level, slope and timing as in CL1981. Include the separate pitch lags.
    return np.concatenate((np.asarray(state)[..., :3],body),axis=-1)/[
        .032,.022,.52,.125,.125,.095,.075,.120]


def response(query, sites, credit, width, *, exclude_self=False):
    distance = np.sum((query[:,None,:]-sites)**2,axis=2)
    if exclude_self:
        np.fill_diagonal(distance,np.inf)
    kernel = np.exp(-.5*distance/(width**2))
    mass = kernel.sum(axis=1,keepdims=True)
    # Shrink toward unchanged when unsure or far from any prior observations.
    w = kernel/(.65+mass)
    mean = w@credit
    return mean-.55*np.sqrt((w*w)@(credit**2))


class Policy:
    def __init__(self, centers, actions, sites, credit, width):
        self.centers,self.actions,self.sites,self.credit = (
            np.asarray(x,dtype=float) for x in (centers,actions,sites,credit))
        self.width = float(width)
        if (self.centers.shape!=(motor.K,6) or self.actions.ndim!=2
                or self.actions.shape[1]!=motor.DIM or not len(self.actions) or self.actions[0].any()
                or self.sites.ndim!=2 or self.sites.shape[1]!=8 or not len(self.sites)
                or self.credit.shape!=(len(self.sites),len(self.actions))
                or self.credit[:,0].any() or not 0.<self.width<=10.
                or not all(np.isfinite(x).all() for x in
                           (self.centers,self.actions,self.sites,self.credit))):
            raise ValueError("Invalid local feedback policy")

    def choose(self,state,body):
        if body is None or not motor.amplitude(state):
            return 0
        x = features(state,body)[None]
        scores = response(x,self.sites,self.credit,self.width)[0]
        return int(scores.argmax()) if scores.max()>.012 else 0
