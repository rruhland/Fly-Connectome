"""CL295. Two direct readout decisions with a common six-command prefix."""
import numpy as np
from . import drive_switch as timing,surface_memory as table

CUT = 6
ADJUSTMENT = np.array([-.10,.08])


def options(player,arm,h):
    f,d = table.forecast(player,h)
    normal,_ = table.action(player,arm,h,f,False)
    changed,_ = table.action(player,arm,h,f+d@ADJUSTMENT,True)
    return np.stack((normal,changed)),f,d


def commands(paths,ref,limits):
    """Index = table bit + 2 * drive bit. No delivered commands can be recalled."""
    programs = np.stack([timing.pursue(paths[i%2],ref,limits,3*(i//2),0) for i in range(4)])
    result = np.repeat(programs[:,None],4,axis=1)
    stride,lo,hi = limits[:,:5]
    targets = np.stack([timing.references(u,ref,limits) for u in paths])
    for i,start in enumerate(programs):
        current = timing.references(start[:CUT],ref,limits)[-1]
        for j in range(4):
            if i==j:
                continue
            x = current.copy()
            for n in range(CUT,len(start)):
                goal = targets[j%2,min(n+3*(j//2),len(start)-1)]
                result[i,j,n] = np.clip((goal-x)/stride,-.8,.8)
                x = np.clip(x+result[i,j,n]*stride,lo,hi)
    assert np.max(abs(result))<=.8
    return result
