"""CL1977. Direct learned rates with bounded displacement, no timed strokes."""
import numpy as np
from . import field_rates as rates
from . import field_budget

BUDGET = field_budget.bounds("pulse")


def ceiling(space,change):
    return np.minimum(np.minimum(space,np.floor((space+change)/2.)),np.floor((space+3.*change)/3.))


def action(w,ref,prev,q,dq,h,v,single):
    x = rates.basis(ref,prev,q,dq,h,v)
    want = np.sum(w.reshape(-1,3,rates.WIDTH)*x,axis=-1)
    step = field_budget.clip(want,ref,prev,BUDGET)
    return np.minimum(step,ceiling(-ref,BUDGET[2])) if single else step
