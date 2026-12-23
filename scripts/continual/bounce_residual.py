"""Read the table inverse on its own stream and the learned change on issued history."""
import numpy as np


class Residual:
    """One 30 Hz acknowledged action spans two 60 Hz player ticks.

    Keep the table coefficient, goal and state untouched. For an updated
    horizon replace just the change in its readout. The physical regression
    expects the measured start, issued reference, previous acknowledged
    action and a stationary half-cycle, exactly as in Issued.observe.
    """

    def __init__(self,player,learner,home,*,measured=True,scale=True):
        self.player = player
        self.learner = learner
        self.measured = measured
        self.origin = np.asarray(home,float).copy()
        # Before clipping, a pitch increment is multiplied by 2.5 in Ready.
        self.factor = np.array([.5,.2,.2,.2,.5]) if scale else np.ones(5)
        self.model = learner.model
        if player.model is not self.model:
            raise ValueError("Expected the player's own inverse")
        self.original = self.model.command
        self.model.command = self.command

    def command(self,goal,velocity,remaining):
        model,learner = self.model,self.learner
        start = learner.start
        if start is None:
            return self.original(goal,velocity,remaining)
        t = float(np.clip(remaining,2.,len(model.gram)))
        h = int(t)
        upper = t-h
        # Only even horizons receive regression updates. There is at most
        # one such term in the linear interpolation.
        even = h+h%2
        mix = upper if h%2 else 1.-upper
        if not mix or not learner.weights()[even//2-1]:
            return self.original(goal,velocity,remaining)
        def table(k):
            return learner.original(k) if k%2 else learner.prior[k//2-1]
        base = table(h)
        if upper:
            base = base+upper*(table(h+1)-base)
        delta = mix*(learner.coefficient(even)-table(even))
        aim = goal+(t-remaining)*velocity
        stride = model.stride
        simulated = np.vstack(((aim-model.state[0])/(stride*t),velocity/stride,model.state[1:]))
        if self.measured:
            # The physical origin is the reference at release. A stationary
            # tool can already be deflected from it under load.
            shift = self.origin-self.player.rest
            actual = np.vstack(((aim+shift-start[0])/(stride*t),velocity/stride,start[1:]))
        else:
            actual = simulated
        return base@simulated+self.factor*(delta@actual)
