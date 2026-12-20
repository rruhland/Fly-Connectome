"""CL656. Separate desired joint position from movement strength."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_motion as prior
from .follow_motion import bridge,job,Follow

ROOT = Path('artifacts/cl656_velocity_authority')
GAINS = (1.,.5,.75,1.25,1.5)
ROLES = ('rolling','untouched','half','soft','firm','strong')


def scale(values,k):
    z = values.copy()
    z[:,0] += (1.-k)*values[:,1]
    z[:,1:] *= k
    return z


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.add(Path(__file__))

    def actors(self,key):
        actor = super().actors(key)[1]
        ticks,base = map(np.stack,zip(*[(actor.t,actor.code),*actor.next]))
        return [Follow(self.stride,self.prior[0],scale(base,k),ticks) for k in GAINS]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
