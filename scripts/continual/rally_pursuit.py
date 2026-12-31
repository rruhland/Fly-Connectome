"""CL1961. Match a learned terminal drive without early side labels."""
import numpy as np

from . import posture_reserve as front


def early(packets, step, reserve=True):
    """Read until now. Remain free to turn either way before visible motion."""
    off = np.zeros(5)
    writes = []
    first = None
    side = 0
    for k,x in enumerate(packets):
        if first is None and x is not None and x[4]<-.85:
            first = k
            if k<=14 and x[2]<1.12 and x[1]<1.20:
                side = int(np.sign(x[0]+.6*x[3]))
        if first is None and k<14 and reserve:
            target = np.array([0.,.12,.52,0.,0.])
            speed = .58
        elif side and k-first<9:
            target = np.array([1.1*side,.7,1.29,-.06,.8*side])
            speed = .8
        else:
            target = np.zeros(5)
            speed = .6
        v = np.clip((target-off)/step,-speed,speed)
        off += v*step
        writes.append(v)
    return np.asarray(writes).reshape(-1,5),off,first,side


def join(base,offset,step):
    """Spend available angular travel early to enter the practiced terminal motion."""
    gap = offset/step
    tape = np.empty_like(base)
    for k,u in enumerate(base):
        tape[k] = np.clip(u-gap,-.8,.8)
        gap += tape[k]-u
        if abs(gap).max()<1.e-10:
            tape[k+1:] = base[k+1:]
            break
    return tape


def drive(model,goal,ready,offset,limits,lead,style):
    """Use only the ordinary optical forecast and own state."""
    code = model.code(goal)
    if style=="direct":
        return front.approach(code, ready+offset, limits)
    sign = np.sign(goal[0])
    step = limits[0]
    anchor = np.array([sign*.55,.68,1.15,-.08,sign*.25])
    terminal = np.array([sign*1.15,.75,1.36,-.07,sign*.87])
    anchor += np.clip(terminal-anchor,-.65*step*lead,.65*step*lead)
    base = front.approach(code,ready+anchor,limits)
    return join(base,offset-anchor,step)


def low(f):
    return front.low(f) and f[2]<.49
