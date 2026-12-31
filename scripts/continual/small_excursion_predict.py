"""CL2002. Response forecast from a completed, public calibration receipt."""
from dataclasses import dataclass
import numpy as np

INTERVALS = 12


def evidence(q, issued, signature):
    """Observed pitch counts relative to Ready, before and after acknowledged commands."""
    q = np.asarray(q,dtype=float)
    issued = np.asarray(issued,dtype=float)
    goal = np.asarray(signature,dtype=float)
    if (q.ndim!=3 or q.shape[1:]!=(INTERVALS+1,3) or issued.shape!=q[:,1:].shape
            or goal.shape!=(3,) or not all(np.isfinite(x).all() for x in (q,issued,goal))
            or np.max(abs(goal))>4.):
        raise ValueError("Bad calibration record")
    if np.any(issued[:,:3]!=goal) or np.any(issued[:,3:]!=0.):
        raise ValueError("Expected the actual calibration receipt")
    x = (q[:,1:]-q[:,:1]).reshape(len(q),-1)
    if np.max(abs(x))>12.:
        raise ValueError("Calibration outside practice range")
    return x


@dataclass(frozen=True)
class Forecast:
    center: np.ndarray
    mean: np.ndarray
    slope: np.ndarray

    def response(self,x):
        return self.mean+(np.asarray(x)-self.center)@self.slope
