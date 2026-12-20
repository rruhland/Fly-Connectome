"""CL657. Obtain matched outcomes of six learned, observation-dependent actions."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_motion as prior, paired_rosters as later
from .follow_motion import bridge,job,Follow,Update

ROOT = Path('artifacts/cl657_action_panel')
ROLES = ('rolling','fixed_left','fixed_middle','fixed_right','update_left','update_middle','update_right')


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(later.__file__)))

    def actors(self,key):
        variants = [super(Readout,self).actors(np.r_[key[:6],direction]) for direction in (-1,0,1)]
        return [v[k] for k in (1,2) for v in variants]


def run(slot):
    folder = ROOT/('practice' if slot<4 else 'later')
    with patch.multiple(job,ROOT=folder,ROLES=ROLES),patch.object(bridge,'Bank',Readout),patch.object(
            job.cuts,'cases',job.cuts.cases if slot<4 else later.cases):
        job.run(slot%4)


if __name__=='__main__':
    run(int(sys.argv[1]))
