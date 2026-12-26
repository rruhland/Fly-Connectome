"""CL1593. Direct movement with independently sourced reach and terminal drive."""
from pathlib import Path

import numpy as np

from . import intercept_memory as motor

ROOT = Path('artifacts/cl1593_drive_swap')
LOCK = '2f58381a4f08e625f8f6cf6b8f6cfb3ab19bb3a9f95135a6d7b7cda8d032ee46'
BANKS = (908,1493,1498)
ROLES = tuple((a,b) for a in BANKS for b in BANKS)


def combine(reach,drive):
    code = reach.copy()
    code[5:10] = drive[5:10]
    return code


def issue(keys,banks,forecast,ref,limits,role):
    """Select a complete stroke without enumerating alternatives."""
    idx,w = motor.address(keys,forecast)
    a,b = role
    code = w@banks[a][idx]
    if b!=a:
        code = combine(code,w@banks[b][idx])
    return motor.decode(code,60*forecast[2],ref,limits)


def actions(keys,banks,forecast,ref,limits):
    idx,w = motor.address(keys,forecast)
    donors = {k:w@banks[k][idx] for k in BANKS}
    codes = np.stack([combine(donors[a],donors[b]) for a,b in ROLES])
    rates = np.stack([motor.decode(c,60*forecast[2],ref,limits) for c in codes])
    return codes,rates
