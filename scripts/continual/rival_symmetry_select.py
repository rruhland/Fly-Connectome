"""CL1995. Compare earlier and revised hints before preparation with one public path."""
import numpy as np
from . import rally_handover_live as live


def idle(hint):
    if hint is None:
        return True
    x,y,t=hint[:3]
    return bool(y<=1.16 and not live.prior.low.choice(hint) and
                (abs(x)<(.05 if y<1.10 else .10) or t>=.55))


def select(old,fresh,version):
    """Protect the existing high drive and avoid withdrawing an active reach."""
    if version not in ("settle","lateral","full","fixed","wide"):
        raise ValueError(version)
    if version=="settle" or fresh is None or live.prior.high.use(old):
        return old
    x=np.clip(np.asarray(fresh),[-.50,.66,.20,-4.,-7.,-6.],[.50,1.38,.76,4.,-.6,4.])
    if version=="lateral" and old is not None:
        x=np.r_[x[0],old[1:]]
    if version=="wide" and old is not None and abs(old[0]-x[0])<.085 and not idle(old):
        return old
    return old if idle(x) and not idle(old) else x
