"""CL1199. A single external picture before the setup moves on new installations."""
from contextlib import contextmanager,nullcontext
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import grip_pose_play as player,frame_space_score as framing,camera_bump
from .mixed_install import play,desk,previous,prior,changing_clock,camera_carry,span

ROOT = Path('artifacts/cl1199_frame_play')
ROLES = ('guided','startup','original','fixed')
ANGLES = ((4.8,-3.9),(-2.6,5.7),(-5.3,2.1),(2.7,-4.7))
TILT = (-4.,2.5,-2.5,3.8)
WRIST = (54,32,59,40)
SIDE = ((32,53),(51,35),(43,58),(55,30))
ROLL = (5.,-7.,6.,-4.)
TOOLS = dict(a=[(14.,2.9,.51),(33.,6.2,.25)],b=[(10.,1.8,.54),(27.,4.1,.24)],
             c=[(17.,3.6,.49),(35.,6.3,.20)],d=[(9.,2.1,.47),(29.,5.4,.24)])
ORDER = ('3201','1302','2310','0123')
HEIGHTS = ((329,233,302,218,315,260,243,333,280),(226,325,309,266,337,234,294,316,326),
           (313,248,331,221,273,315,246,328,332),(320,223,261,333,232,306,326,251,235))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1199000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=119901+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        level = None if j==8 else prior.LEVEL[int(ORDER[g][j//2])]
        yield (key,level,angle,j),((3-g)%4,21990+g),wrist,offset


class Memory(player.Memory):
    def __init__(self,role):
        super().__init__('measured')
        self.intervention = role
        self.setup_report = None
        if role=='startup':
            self.method = 'startup'


def scatter(g):
    return np.random.default_rng(1199900+g).uniform(-.55,.55)


def camera(rig,angle):
    class Mounted(type(rig)):
        def table(self):
            return framing.tilt(super().table(),angle)
    return Mounted(**vars(rig))


def initial(g,rig,sensor,role):
    # The rigidly mounted paddle is stationary at the origin before calibration.
    pose = framing.optics.Frame(None,np.zeros(3),framing.unseen_mount.rotation(ANGLES[g][0]))
    image = framing.still(camera(rig,TILT[g]),sensor,1199800+g,pose)
    guide = framing.tool.guide(image)
    return dict(guide=guide,applied=framing.applied(guide,role,scatter(g)))


@contextmanager
def installation(g):
    scene = play.sim.play.desk
    with previous.setup(g):
        inner = play.episode
        original = camera_bump.roll_scene
        @contextmanager
        def episode(engine,group,item,last,learner):
            assert group==g
            j = item[0][3]
            learner.wall = 'blue' if g in (0,2) else 'light'
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,drive=learner.drive)
                return engine(header,sample)
            @contextmanager
            def mounted(roll):
                with original(roll):
                    earlier = play.view
                    @contextmanager
                    def view(*args):
                        with earlier(*args):
                            source = play.sim.motor.prior
                            make = source.rig_for
                            def build(*params):
                                rig,sensor = make(*params)
                                sensor = replace(sensor,age=SIDE[g][int(1<=j<5)]*.001)
                                if learner.setup_report is None:
                                    assert not j
                                    learner.setup_report = initial(g,rig,sensor,learner.intervention)
                                return camera(rig,TILT[g]+learner.setup_report['applied']),sensor
                            with patch.object(source,'rig_for',build):
                                yield
                    with patch.object(play,'view',view):
                        yield
            with patch.object(camera_bump,'roll_scene',mounted),inner(send,g,item,last,learner) as out:
                assert learner.setup_report is not None
                out[0].update(framing=learner.setup_report,release_z=HEIGHTS[g][j]*.001)
                yield out
                w, = out[2]
                assert w.start[2]==out[0]['release_z']
        class Drop(scene.World):
            def __init__(self,rig,seed,kind):
                super().__init__(rig,seed,kind)
                j = seed-119901-9*g
                assert 0<=j<=8
                self.start[2] = HEIGHTS[g][j]*.001
                self.ball[:] = self.start
                self.velocity[1] += .065+(.052,-.041,.047,-.055)[g]*(-1 if 2<=j<=6 else 1)
        with (patch.object(changing_clock,'sensor_shift',lambda shift:nullcontext()),
              patch.object(scene,'World',Drop),patch.object(camera_carry,'ORIGINAL',span.episode),
              patch.object(prior.prior,'shift',lambda g,j:ROLL[g]),
              patch.object(prior.prior.old.prior.clocks,'AGES',WRIST),
              patch.object(prior.prior.old.tools.blades,'BLADES',TOOLS),
              patch.multiple(play,offers=offers,episode=episode,SCRIPT='mixed_install')):
            yield


@contextmanager
def setup(g):
    with (patch.object(player.panel,'setup',installation),player.setup(g),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
