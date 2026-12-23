"""Feedback from accepted pitch increments to the table player's internal targets."""
import numpy as np

from .bounce_pitch import PITCH


def unwind(player,bus,reference,issued,mode):
    """Intervene only after a completed exchange, in the player's joint basis."""
    proposal = player.ref[PITCH]
    sent = bus.sent[PITCH]
    excess = proposal-sent
    actual = issued[PITCH]
    if mode=="prior":
        return
    if mode=="limit":
        correction = -excess
    elif mode=="lift":
        correction = -np.minimum(excess,0.)
    elif mode=="down":
        correction = -np.maximum(excess,0.)
    elif mode=="half":
        correction = -.5*excess
    elif mode=="issued":
        correction = actual-proposal
        sent[:] = actual
    elif mode=="shift":
        correction = actual-sent
        sent[:] = actual
    elif mode=="loaded":
        rejected = (actual>=reference[PITCH]) & (excess<0.)
        correction = -np.where(rejected,excess,0.)
    else:
        raise ValueError("Unknown correction")
    proposal[:] = np.clip(proposal+correction,player.lo[PITCH],player.hi[PITCH])
