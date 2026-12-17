"""CL419. Ask an associative policy for a previously observed effect."""
import numpy as np
from . import motion_attention as motor,pulse_feedback as interface

ROLES = ('observed','ignore','shuffled','wins','intention','all')
SIDES = (-1,1)


def lateral(f,v):
    return float(np.clip(f[0]+.60*v[0],-.8,.8)/.32)


def memories(f,u,intended,observed,won):
    visible = np.isfinite(observed)
    successes = visible & won
    def bank(mask,labels):
        return np.column_stack([f[mask],labels]),u[mask]
    labels = observed[visible]
    return dict(observed=bank(visible,labels),ignore=bank(visible,np.zeros_like(labels)),
        shuffled=bank(visible,np.random.default_rng(419).permutation(labels)),
        wins=bank(successes,observed[successes]),intention=bank(visible,intended[visible]),
        all=bank(slice(None),intended))


def command(bank,role,f,sign,ref,limits):
    q = np.r_[f,0 if role=='ignore' else sign]
    u = motor.recall(*bank,q,'small')
    return interface.quantize(np.asarray(ref)[:5],limits,u)
