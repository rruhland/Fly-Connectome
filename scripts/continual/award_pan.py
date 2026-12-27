"""CL1645. A common preparation on receipt, followed by a cue-specific stroke."""
from pathlib import Path

import numpy as np

from . import late_meeting as meeting

ROOT = Path('artifacts/cl1645_award_pan')
LOCK = 'cca674906a654725dde13a82ad7da1869959fd6a9c530a58777286695f8c328e'
OFFSETS = (0.,-.5,.5)
WIDTH = 12


def pulse(offset, limits):
    """The next optical packet, its timing and sibling identity are unavailable."""
    t = np.arange(WIDTH+1)/WIDTH
    u = np.zeros((WIDTH,5))
    u[:,0] = offset*np.diff(t*t*(3.-2.*t))/limits[0,0]
    if abs(u).max()>.8:
        raise ValueError('Pan step outside the movement limit')
    return u


def window(row):
    end = row['requests'][1]['tick']
    # The first receipt corresponds to the initial serve. The next one
    # records the arm's first legal return. Both are public inputs.
    _,start = [j for j,o in enumerate(row['obs'][:end]) if o[0]]
    assert end-start>=WIDTH and not np.any(row['actions'][start:end])
    return start,end


def endings(source, ref, limits):
    """Translate relative joint codes to keep the two absolute goals fixed."""
    shift = np.subtract(source['ref'],ref)
    original = np.array(source['prior_code'])
    original[:5] += shift
    clock = 60*source['f'][2]
    first = meeting.motor.decode(original,clock,ref,limits)
    first = np.pad(first,((0,meeting.HORIZON-len(first)),(0,0)))
    best = int(np.argmin(source['scores']))
    code = np.array(source['codes'][best])
    code[:5] += shift
    second = meeting.decode(code,clock,first[:meeting.PREFIX],ref,limits)[0]
    return np.stack((first,second))
