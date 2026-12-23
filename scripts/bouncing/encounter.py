"""One public optical stream and one acknowledged 30 Hz joint exchange."""
import numpy as np

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_goal import Goal
from scripts.continual.bounce_issued import Issued
from scripts.continual.bounce_mount import Mounted
from scripts.continual.bounce_time import Clock
from .control_score import build

RANGE_ROLES = {"range":"compete","range_frozen":"frozen","range_cold":"cold"}
PAN_ROLES = {"pan":"compete","pan_frozen":"frozen","pan_cold":"cold","sweep":"compete"}
LAST_ROLES = {"pan":"sense_last","pan_cold":"sense_last_cold","pan_frozen":"sense_last_frozen"}
FEEDBACK_ROLES = {"sense":"compete","sense_frozen":"frozen","sense_cold":"cold",
                  **{alias:PAN_ROLES[role] for role,alias in LAST_ROLES.items()}}
PAN_ROLES.update(FEEDBACK_ROLES)
RANGE_ROLES.update(PAN_ROLES)


class Observer:
    """Record-only acknowledgement for comparator policies with their own updates."""
    def __init__(self, stride):
        self.stride = stride
        self.reset()

    def reset(self):
        self.last = None

    def observe(self, tick, q, reference):
        if self.last is not None:
            np.testing.assert_allclose(reference,self.last,rtol=0.,atol=1.e-8)

    def acknowledge(self, reference):
        self.last = reference.copy()


class Encounter:
    """Start with clean timing context. Only motor statistics can cross drops."""
    def __init__(self, model, q, role, *, memory=None, roll=0., limits=None):
        self.role = role
        role = RANGE_ROLES.get(role,role)
        if role not in ("hold","reset","cold","frozen","issued","broken","compete","carry","rotated"):
            raise ValueError("Unknown controller")
        if memory is not None and role not in ("carry","rotated") and self.role not in ("pan","sweep"):
            raise ValueError("Only carry roles accept a motor history")
        base = role if role in ("cold","reset") else "goal_frozen"
        self.policy, self.goal = build(model,q,base)
        bus = self.policy.motor.__self__
        self.player = p = bus.player
        if limits is not None:
            limits = np.asarray(limits,float)
            if (limits.shape != (5,2) or not np.isfinite(limits).all()
                    or (q < limits[:,0]).any() or (q > limits[:,1]).any()):
                raise ValueError("Initial pose outside joint limits")
            bus.limits = bus.limits.copy()
            bus.limits[1:],p.lo,p.hi = limits.T,limits[:,0],limits[:,1]
        if role == "cold":
            self.goal = Goal(p)
        if self.role in RANGE_ROLES:
            self.goal.height = self.goal.direction = False
        if roll and self.goal:
            p.arm = Mounted(p.arm,roll)
        if role in ("compete","carry","rotated") or (role=="cold" and self.role in FEEDBACK_ROLES):
            self.learner = Competitive(p,memory,broken=role=="rotated")
        elif role in ("issued","broken"):
            self.learner = Issued(p,broken=role=="broken")
        else:
            self.learner = Observer(model.bank.stride)
        self.clock = Clock()
        self.previous = self.packet = None
        self.reads = 0

    def capture(self, stamp, point):
        self.clock.capture(stamp,point)

    def read(self, stamp):
        position = self.clock.read(stamp,True)
        self.accept(position)

    def accept(self,position,*,velocity=None):
        self.packet = None
        if velocity is not None:
            self.packet = np.r_[position,velocity,0.]
        elif position is not None and self.previous is not None:
            self.packet = np.r_[position,30*(position-self.previous),0.]
        self.previous = position
        self.reads += 1

    def choose(self, q, reference):
        if self.role == "hold":
            return np.zeros(5)
        if self.reads != (self.policy.tick+1)//2+1:
            raise RuntimeError("Expected one optical read per exchange")
        if self.policy.tick:
            if self.policy.step(None,q).any():
                raise RuntimeError("Unexpected intermediate output")
        return self.policy.step(self.packet,q)
