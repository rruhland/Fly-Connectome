"""One inverse read across a late 30 Hz desk update. No queued commands."""
import numpy as np


class Flow:
    """Separate the stroke's lead from its duration at a clamped deadline.

    CL694 consumes two internal ticks per exchange. The desk can advance
    a predicted deadline all the way to its first tick. In that case the
    next exchange has no active ticks unless a new fit arrives. A still
    descending camera mark can support one more read at the same horizon.
    The inverse continues to learn exclusively from acknowledged targets.
    """

    def __init__(self):
        self.used = []

    def apply(self,action,player,learner,q,samples,center,now,active,vertical):
        # Called on raw CL694 output, before pitch scaling and travel limits.
        # player.tick already points one step past the latest internal tick.
        if (active is None or now<=active or player.deadline is None
                or player.tick-player.deadline!=4 or np.any(action)
                or len(samples)<2):
            return action
        latest = samples[-1]
        if (latest["point"] is None or not active<=latest["sampled"]<=now
                or not 0.<=now-latest["stamp"]<=.065
                or not .004<latest["point"][2]-center[2]<.42):
            return action
        previous = next((s for s in reversed(samples[-3:-1]) if s["point"] is not None),None)
        if (previous is None or not .015<=latest["stamp"]-previous["stamp"]<=.105
                or previous["point"][2]-latest["point"][2]<.005):
            return action
        # last is the change actually acknowledged, in normalized motor units.
        eligible = (np.asarray(vertical)<0.) & (learner.last[1:4]<0.) & learner.current_valid[1:4]
        if not eligible.any():
            return action
        deadline = player.deadline
        player.deadline = player.tick
        try:
            step = player.read(q)[1:4]
        finally:
            player.deadline = deadline
        # A single fresh response in the 60 Hz basis, held across two ticks.
        # Never increase the previous pitch step or reverse another axis.
        candidate = np.where(eligible,np.minimum(0.,np.maximum(
            2.*step,learner.last[1:4]/2.5)),0.)
        if not np.any(candidate):
            return action
        result = action.copy()
        result[1:4] = candidate
        self.used.append(round(1000*(now-active)))
        return result
