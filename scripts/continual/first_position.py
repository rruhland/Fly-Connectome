"""CL567. Retain the first position used by the camera finite difference."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import body_retest as prior
from .body_retest import job,source,study

ROOT = Path('artifacts/cl567_first_position')


class FirstPosition:
    def __init__(self,flight,first,second):
        if not np.isfinite([first,second]).all() or not 1.5<=second-first<=2.52:
            raise ValueError('Need two known exposure times 25 to 42 ms apart')
        self.flight = flight
        self.first,self.second = first,second
        self.pending = True

    def update(self,tick,x,plane):
        if self.pending and x is not None:
            self.pending = False
            if tick==self.second:
                # VisibleReturns uses the position and the previous vertical
                # velocity only for split detection. There is no derivative at
                # the first sample. Seed position without running that check.
                p = np.asarray(x[:3])-(self.second-self.first)/60*np.asarray(x[3:6])
                if self.flight.recent:
                    raise ValueError('Expected a fresh optical stream')
                self.flight.recent.append((self.first,p))
                self.flight.recent.append((tick,np.array(x)))
                return None
        return self.flight.update(tick,x,plane)


def transform(survey,role,make,*args):
    if role!='early':
        raise ValueError(role)
    step = prior.transform(survey,'online',make,*args)
    camera = step.__self__.player.flight
    camera.flight = FirstPosition(camera.flight,0,2)
    return step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,('early',),fn,(*extra,Path(__file__),Path(prior.__file__),Path(prior.fit.__file__)))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=transform,condition=prior.condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
