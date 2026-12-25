"""CL1052. New mechanics enter both the camera and the actual ball collision."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

from . import dual_clock as clocks,novel_blades as blades,variable_setup as source
from .dual_clock import base,play,sim

ROOT = Path('artifacts/cl1052_blade_sessions')
ROLES = ('nearest','shadow')
TOOLS = ('slow','mixed','fast','rigid')
SCHEDULE = ('AABBCCBBAA','AADDCCDDAA','AADDCCDDAA','AABBCCBBAA')
SIDE = ('0011223300','0111222330','0011122330','0112223300')
BALL = ('0011011100','1100100011','0011011100','1100100011')
FLEX = sim.play.desk.optics.Flex


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    with patch.multiple(source,SCHEDULE=SCHEDULE,SIDE=SIDE):
        for (key,_,a,j),place,wrist,offset in base.offers(g):
            key = dict(key,seed=105201+11*g+j,flex=TOOLS[g]!='rigid')
            level = None if j==10 else (.74,.83)[int(BALL[g][j])]
            yield (key,level,a,j),(place[0],place[1]+2600),wrist,offset


class Response:
    def __init__(self,kind):
        self.modes = [(FLEX(w,d),gain) for w,d,gain in blades.BLADES[kind]]

    @property
    def omega(self):
        return self.modes[0][0].omega if self.modes else 1.

    @omega.setter
    def omega(self,value):
        scale = value/self.omega
        for mode,_ in self.modes:
            mode.omega *= scale

    def __copy__(self):
        return deepcopy(self)

    def advance(self,dt,speed):
        # The original rig multiplies the latent offset by .65 at the face.
        return sum(gain*f.advance(dt,speed) for f,gain in self.modes)/.65


class Memory(clocks.Memory):
    def __init__(self,k):
        super().__init__('separate')
        self.shadow = k=='shadow'
        self.response = None

    def calibrate(self,q,frames):
        super().calibrate(q,frames)
        self.response = blades.prior.identify(q,frames,self.age)

    def update(self,x,cue,lesson,origin):
        if self.shadow:
            return source.control.Visual.update(self,x,cue,lesson,origin)
        super().update(x,cue,lesson,origin)


@contextmanager
def episode(engine,g,item,last,learner):
    with (patch.object(sim.play.desk.optics,'Flex',lambda *_:Response(TOOLS[g])),
          clocks.episode(engine,g,item,last,learner) as (initial,act,worlds)):
        initial.update(start_response=learner.response)
        yield initial,act,worlds
        assert worlds[0].rig.blade_gain==(.65 if item[0][0]['flex'] else 0.)


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='dual_clock',ROLES=ROLES,
                          Calibration=Memory,episode=episode,offers=offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
