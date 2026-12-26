"""CL1293. A different ball and contact law on development installations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import elbow_play as previous
from .elbow_play import play,player,desk,camera_carry,changing_clock
from . import flexible_desk as physics
from . import drop_start as prior

ROOT = Path('artifacts/cl1293_sliding_drop')
ROLES = ('online','startup')
HEIGHTS = ((244,286,255,236,276,265,222,281,246),(274,251,239,263,285,222,251,269,255),
           (282,235,265,279,230,245,285,261,261),(251,263,280,221,257,281,237,255,251))
LEVEL = (.46,.56)
ANGLES = ((-3.6,3.9),(4.1,-4.),(-4.3,3.5),(3.6,-4.3))
FIRST = 129301
BASE = physics.World
RADIUS = .020
INERTIA = 2/3  # I / (mass * radius squared)
FRICTION = (.19,.26,.13,.22)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[(g%2)^int(2<=j<=4)]


def offers(g):
    rng = np.random.default_rng(1293000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.6,1.6)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = (g,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((5-g)%4,22930+g),wrist,offset


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(12930000+seed)
    direction = (-1 if g==3 and 3<=j<=5 else 1)
    return np.array([-direction*rng.uniform(19.,32.),rng.uniform(-3,3),rng.uniform(-5,5)])


def slide(v,w,n,surface,normal_impulse,mu):
    """Velocities are per unit mass, after the normal impulse at a sphere contact."""
    arm = -RADIUS*n
    slip = v+np.cross(w,arm)-surface
    tangent = slip-n*(slip@n)
    correction = -tangent*(INERTIA/(1+INERTIA))
    magnitude = np.linalg.norm(correction)
    limit = max(0.,mu*normal_impulse)
    if magnitude>limit:
        correction *= limit/magnitude
    return v+correction,w+np.cross(arm,correction)/(INERTIA*RADIUS**2)


class Ball(BASE):
    def __init__(self,rig,seed,kind):
        super().__init__(rig,seed,kind)
        g,j = divmod(seed-FIRST,9)
        assert 0<=g<4
        self.start[2] = HEIGHTS[g][j]*.001
        self.ball[:] = self.start
        self.spin = spin(seed)
        self.mu = FRICTION[g]

    def move(self,dt,gravity,previous,current,t):
        old = len(self.hits)
        before = self.velocity.copy()
        super().move(dt,gravity,previous,current,t)
        if old==len(self.hits):
            return
        n = current.rotation[:,2]
        if gravity:
            before[2] -= 9.81*physics.INTERVAL/20
        normal = (self.velocity-before)@n
        now = self.rig.face(current)
        # Follow the same material point on the moving paddle.
        local = current.rotation.T@(self.ball-now)
        local[2] = .006
        other = self.rig.face(previous)+previous.rotation@local
        surface = (now+current.rotation@local-other)/dt
        self.velocity,self.spin = slide(self.velocity,self.spin,n,surface,normal,self.mu)
        self.hits[-1]['outgoing'] = self.velocity.tolist()


@contextmanager
def setup(g):
    with (patch.object(prior,'HEIGHTS',HEIGHTS),previous.setup(g),
          patch.object(play.sim.play.desk,'World',Ball),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot)
