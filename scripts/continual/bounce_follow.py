"""Advance estimates of later arrivals only after an observed upward flight."""
import math


def rising(samples):
    """Use a short, contiguous camera window. No extrapolated marks."""
    seen = [(s["stamp"],s["point"][2]) for s in samples[-5:] if s["point"] is not None]
    if len(seen)<2:
        return False
    (t0,z0),(t1,z1) = seen[-2:]
    return .015<t1-t0<.10 and z1-z0>.008


class Follow:
    """Apply a shift in the table player's time basis, before desk clamping."""
    def __init__(self,player,samples,ticks):
        if not math.isfinite(ticks) or not -2.<=ticks<=4.:
            raise ValueError("Invalid follow-up timing")
        self.ticks = ticks
        self.samples = samples
        self.seen = False
        self.original = player.update
        player.update = self.update

    def update(self,packet):
        self.seen = self.seen or rising(self.samples)
        deadline,xy,velocity = packet
        if self.seen:
            deadline -= self.ticks
        self.original((deadline,xy,velocity))
