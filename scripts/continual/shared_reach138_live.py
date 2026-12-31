"""CL2138 direct continuation for a CL2095 public player. Load acquired arrays only."""
from pathlib import Path
import numpy as np

from . import shared_reach138_online as online

base = online.base
WEIGHTS = base.ROOT/"deployment.npz"


def load(files):
    modules = (online,online.feedback,base,base.servo,base.servo.wide,base.forecast,base.forecast.check,
               online.vision,online.vision.transit,online.vision.transit.cam)
    files.update({Path(__file__),WEIGHTS,*(Path(m.__file__) for m in modules)})
    with np.load(WEIGHTS,allow_pickle=False) as saved:
        early = base.forecast.Readout(*(saved[k] for k in ("center","scale","X","gram","mean")))
        prep = base.Prepare(*(saved[k] for k in ("keys","advantage","pose","score")))
        banks = [base.Bank(*(saved[k+t] for k in ("x","z","c"))) for t in ("0","1")]
    return online.Skill(early,prep,banks)


def seed(player,wide):
    """Call once per fresh CL2095 ordinary player, before its first state snapshot."""
    return online.seed(player.retarget,wide)


def extend(controller,skill):
    """Pass CL2095.Controller and a shared immutable skill to get the controller class."""
    return online.extend(controller,skill)
