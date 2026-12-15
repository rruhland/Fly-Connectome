"""CL257. Single post-bounce update of a running CL242 movement."""
import numpy as np
from . import recall_motor as motor
from .recall_motor import path,cam


def cue(track):
    descending = False
    rising = 0
    for i,x in enumerate(track):
        if x is None:
            rising = 0
            continue
        if x[4]>=-.85 or x[1]<=-1.34:
            break
        descending |= x[5]<-.2
        rising = rising+1 if descending and x[5]>.2 else 0
        if rising==2:
            return i


def project(packet,i):
    f,_ = cam.flight(packet,True)
    f[2] += i/60.
    return f,np.r_[1.,(np.array(packet)-[0.,-1.,.95,0.,-3.5,2.])/[.25,.3,.2,1.,1.,1.5]]


def revise(bank,j,new,ref,i,n):
    """Use the original demonstration's local readout, without retrieving again."""
    sample = {k:bank[k][j:j+1] for k in ('x','v','impulse','normal')}
    e,_,t = path.differences(sample,new)
    d = np.clip(bank['readout'][j]@e[0],-1.5*path.SCALES,1.5*path.SCALES)
    goal = bank['goal'][j]+d[:5]
    clock = 60*(t[0]+d[5])-i
    return path.motion(goal,bank['rate'][j],clock,np.array(ref),bank['limits'],n-i)


class History:
    def __init__(self):
        self.lanes = {k:cam.Memory(7) for k in ('online','reset','wins','faults')}

    def start(self):
        self.lanes['reset'] = cam.Memory(7)

    def write(self,f,key,target,won):
        for k in ('online','reset','wins' if won else 'faults'):
            self.lanes[k].observe(f,key,target)
