"""CL1984. Optical revision of an acquired move, without an outcome query."""
import numpy as np

from . import rival_lattice as lattice, posture_reserve as front, stroke_phase


class Readout:
    def __init__(self,low,wide,residual,omit=False):
        self.low,self.wide,self.residual=low,wide,residual

    def goal(self,kind,f,ref,q,variation):
        if kind=="low" and variation!="common":
            return self.low.code(f),1.
        if variation=="early":
            return self.wide.old.code(f),1.5
        z=self.wide.read(f,ref,1.,False,0.,-.05)
        if variation!="spread":
            a=self.residual.read(f,ref,q,z)[2]
            z=lattice.transform(f,z,3.*a)
        return z,1.5


def cue(reader,kind,f,ref,q,limits,variation):
    z,lag=reader.goal(kind,f,ref,q,variation)
    return front.approach(z,ref,limits,lag),z


def update(reader,kind,f,start,initial,limits,variation,old,control,seen,ref,q):
    """All positions in radians. 'old' is available at the first cue."""
    k,fresh=seen
    if not np.isfinite(fresh).all() or f[0]*fresh[0]<=0 or abs(fresh[0])<.060:
        return old
    method,gain=control
    if method=="keep":
        return old
    suggested=f+(fresh-f)*gain
    goal,lag=reader.goal(kind,suggested,start,initial,variation)
    step,lo,hi=limits
    span=goal[10]-k
    if span<4.5 or span>34.:
        return old
    def path(origin):
        code=goal.copy()
        code[10]=span
        return front.approach(code,origin,limits,lag)[:46-k]
    if method in ("renew","reset"):
        bias=(q-ref) if method=="reset" else np.zeros(5)
        new=path(ref+bias)
        new[0]=np.clip(new[0]+bias/step,-.8,.8)
    elif method in ("merge","late"):
        new=front.approach(goal,start,limits,lag)
        intended=start+(step*new[:k]).sum(0)
        gap=(ref-intended)/step
        new=new[k:].copy()
        # Pay the remaining goal change before the final drive.
        for j,u in enumerate(new):
            v=np.clip(u-gap/max(1.,span-4.-j),-.8,.8)
            gap+=v-u
            new[j]=v
    elif method=="delay":
        before=reader.goal(kind,f,start,initial,variation)[0]
        return stroke_phase.shift_tape(old,k,before[10],np.clip(goal[10]-before[10],-2.,2.))
    else:
        raise ValueError(method)
    return np.vstack((old[:k],new))
