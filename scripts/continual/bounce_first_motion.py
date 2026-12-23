"""Share a first lift across already active joints using completed encoder samples."""
from collections import deque

import numpy as np


class FirstMotion:
    """One Ready pose only. All inputs are pitch-axis changes in radians.

    The donor and recipient must both have upward commands. No timing,
    release decision, optical extrapolation or new target direction is added.
    """

    def __init__(self):
        self.responses = deque(maxlen=8)

    def observe(self,first,measured,elapsed):
        """Record one completed ~100 ms interval, never the proposed action."""
        if not .083<=elapsed<=.117:
            return
        first,measured = np.asarray(first),np.asarray(measured)
        if (first.shape!=(3,) or measured.shape!=(3,) or
                not np.isfinite([first,measured]).all() or
                np.max(abs(measured))>np.deg2rad(5.)):
            return
        used = first<=-np.deg2rad(.15)
        score = np.divide(measured,first,out=np.zeros(3),where=used)
        self.responses.append((used,np.clip(score,0.,1.)))

    def apply(self,step,vertical,room):
        """Reallocate at most half one lift. Keep aggregate pitch unchanged.

        Call on the opening only, after ordinary scaling and prior to the
        usual final limits and quantization. Room is remaining upward travel.
        """
        step,vertical,room = map(np.asarray,(step,vertical,room))
        if len(self.responses)<2 or not np.isfinite([step,vertical,room]).all():
            return step
        used,scores = map(np.asarray,zip(*self.responses))
        eligible = (used.sum(axis=0)>=2)&(vertical<0.)&(step<0.)
        if eligible.sum()<2:
            return step
        rate = -vertical*scores.sum(axis=0)/np.maximum(1,used.sum(axis=0))
        dst = np.argmax(np.where(eligible,rate,-np.inf))
        src = np.argmin(np.where(eligible,rate,np.inf))
        if rate[dst]<=0. or rate[src]>=.5*rate[dst]:
            return step
        # Transfer whole servo counts to keep rounded pitch equal as well.
        unit = 2*np.pi/4095
        amount = min(-.5*step[src],np.deg2rad(.6),
                     min(room[dst],np.deg2rad(1.75))+step[dst])
        leverage = vertical[src]-vertical[dst]
        if leverage>0.:
            budget = .024-np.maximum(0.,step*vertical).sum()
            amount = min(amount,budget/leverage)
        amount = unit*np.floor(amount/unit+1.e-9)
        if amount<=0.:
            return step
        out = step.copy()
        out[src] += amount
        out[dst] -= amount
        return out
