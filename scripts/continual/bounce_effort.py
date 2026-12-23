"""Experimental coupling of the table's axial drive to the learned response."""
import numpy as np


def opening_gain(window,mode):
    """Favor a stronger opening if little lift is predicted in the first 100 ms.

    Use the same virtual 1.5 degree step as the follow-up timer. The table
    slope maps a 2 m/s fall to about 0.1 m/s of requested paddle speed.
    """
    if mode not in ("carry","local","rotated","opposite","fixed"):
        raise ValueError("Unknown opening gain")
    curve = window.curve("carry" if mode=="opposite" else mode)
    peak = float(max(curve[:3]))
    weak = float(np.clip((.14-peak)/.08,0.,1.))
    return 1.+.5*(1.-weak if mode=="opposite" else weak)
