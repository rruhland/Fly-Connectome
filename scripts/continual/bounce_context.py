"""Test short-horizon inverse improvements separately after motion and holds."""
import numpy as np


class MoveEvidence:
    """The last commanded step is known before the next action is chosen."""
    def __init__(self,horizons,mode):
        if mode not in ("split","swapped","short"):
            raise ValueError("Unknown evidence grouping")
        self.mode = mode
        self.horizons = np.asarray(horizons)
        self.evidence = np.zeros((2,len(horizons)))
        self.count = np.zeros_like(self.evidence)

    def update(self,previous,advantage,valid):
        # Each horizon points to a different initial exchange. Compare
        # forecasts made for that exchange in its own preceding context.
        moving = np.any(previous!=0.,axis=1).astype(int)
        if self.mode=="short":
            moving[:] = 0
        columns = np.flatnonzero(valid)
        rows = moving[columns]
        self.evidence[rows,columns] += advantage[columns]
        self.count[rows,columns] += 1

    def weights(self,previous):
        row = int(np.any(previous!=0.))
        if self.mode=="short":
            row = 0
        if self.mode=="swapped":
            row = 1-row
        scores = self.evidence[row]/(8+np.sqrt(self.count[row]))
        return np.where(self.horizons<=14,np.clip(scores,0.,1.),0.)
