"""CL216. Pursue a different program after observing four encoder changes."""
import numpy as np

OBSERVE = 4
START = OBSERVE+1


def join(original,goal,ref,limits):
    stride,lo,hi = limits[:,:5]
    u = original.copy()
    here,want = ref.copy(),ref.copy()
    for j in range(len(u)):
        want = np.clip(want+stride*goal[j],lo,hi)
        if j>=START:
            u[j] = np.clip((want-here)/stride,-.8,.8)
        here = np.clip(here+stride*u[j],lo,hi)
    same = np.all(original==goal,axis=0)
    u[:,same] = original[:,same]
    return u
