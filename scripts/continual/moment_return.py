"""CL646. Return to table requests with the memory left by one first drop."""
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from . import shared_moments_score as drops,shared_moments as data
from .shared_moments import table
from .follow_motion import bridge,job

ROOT = data.ROOT
ROLES = ('rolling','frozen','carry','rotated','cold')


class Return:
    def __init__(self,files,limits,slot):
        files.update((Path(__file__),Path(job.__file__),Path(drops.__file__)))
        self.bank = data.prior_map(files)
        np.testing.assert_array_equal(self.bank.stride,limits[0])
        self.coef = []
        for k in ROLES[1:]:
            state,_,_ = drops.replay(slot,k,self.bank,files)
            if k=='frozen':
                np.testing.assert_allclose(state.full(),self.bank.prior[0],atol=1.e-10,rtol=0.)
                self.coef.append(self.bank.prior[0])
            else:
                self.coef.append(state.full())

    def actors(self,key):
        base = self.bank.actors(key)[1]
        ticks,values = map(np.stack,zip(*[(base.t,base.code),*base.next]))
        return [table.Follow(self.bank.stride,coef,values,ticks) for coef in self.coef]


def run(slot):
    def model(files,limits):
        return Return(files,limits,slot)
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',model):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
