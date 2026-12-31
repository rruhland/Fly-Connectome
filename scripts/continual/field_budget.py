"""CL1975. Counterfactual asymmetric rate budgets. Simulation only."""
import numpy as np
from . import field_rates as rates

# Negative pitch raises the face near this ready pose. Positive pitch reverses it.
GROUPS = {
    "same":   ((8,8,8),(8,8,8),(4,4,4)),
    "gentle": ((6,8,8),(4,6,6),(3,4,4)),
    "slow":   ((6,12,10),(4,6,6),(4,4,4)),
    "pulse":  ((6,12,10),(4,6,6),(5,7,6)),
}


def bounds(group):
    return np.array(GROUPS[group],float)


def clip(desired,ref,previous,budget):
    """Largest integer next velocity that can still stop at the boundary."""
    neg,pos,change = budget

    def room(space):
        # After the current move, allow k further braking intervals.
        # For our four budgets k<=2, including asymmetric steps of 12.
        return np.minimum(np.minimum(space,np.floor((space+change)/2.)),
                          np.floor((space+3.*change)/3.))

    lo = np.maximum(np.maximum(-neg,previous-change),-room(34.+ref))
    hi = np.minimum(np.minimum(pos,previous+change),room(34.-ref))
    return np.clip(np.rint(desired),lo,hi)


def move(weights,ref,previous,q,dq,gap,speed,budget):
    basis = rates.basis(ref,previous,q,dq,gap,speed)
    want = np.sum(weights.reshape(-1,3,rates.WIDTH)*basis,axis=-1)
    return clip(want,ref,previous,budget)
