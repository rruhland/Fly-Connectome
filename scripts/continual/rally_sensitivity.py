"""CL1897. Neutral diagnostic impulse on the first acquired action only."""
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1897_rally_sensitivity')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'fe298ceb18bd3623db70f326a102e389c23dc91e2494da26c130e8f6aff14198'
OUT = ROOT/'games.json.gz'
RESULT = ROOT/'results.json'
COUNT = 2*np.pi/4096
WIDTH = 6


def adjust(commands, step, sign):
    if sign not in (-1, 1):
        raise ValueError(sign)
    u = commands.copy()
    u[0] = np.clip(u[0]+sign*COUNT/(WIDTH*step), -.8, .8)
    return u


def instrument(actor, sign):
    """One correction accumulated over six writes. Keep learned control intact."""
    original = actor.step
    changes = []
    step = actor.player.bank.limits[0, 0]

    def issue(*args):
        cmd = original(*args)
        if actor.requests and len(changes) < WIDTH:
            changed = adjust(cmd, step, sign)
            changes.append(float((changed[0]-cmd[0])*step/COUNT))
            return changed
        return cmd

    actor.step = issue
    return changes
