"""CL575. Retain the table steering and joint inverse, remove speed maintenance."""
from pathlib import Path
import sys
from . import passive_start as base, passive_loss as runner
from .passive_start import prior,source
from unittest.mock import patch

ROOT = Path('artifacts/cl575_free_steering')
ROLES = ('steer','blank')


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = prior.transform(survey,'online' if role=='steer' else 'cold',make,*args)
    player = step.__self__.player
    player.effect[0] = 0.
    return base.Mask(step).step


def run(i):
    with patch.object(runner,'condition',prior.condition):
        runner.run(i,ROOT,ROLES,transform,(Path(__file__),))


if __name__=='__main__':
    run(int(sys.argv[1]))
