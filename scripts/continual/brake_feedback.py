"""CL1462. Small directional feedback from two completed public intervals."""
import numpy as np

from .signed_effect import History,LEVER,STEP


ORDER = ('base','learned','opposite','raw','frozen','generic','rotated','mirror')


def correct(error,g,lo,hi,*,raw=False):
    """One encoder count per axis at most. Rounding allowance in mm."""
    e = np.sign(error)*max(0.,abs(error)-(0 if raw else STEP*abs(LEVER).sum()))
    gain = g@g
    if gain<=1e-16 or e==0:
        return np.zeros(3,dtype=int)
    target = np.clip(e,np.minimum(lo*g,hi*g).sum(),np.maximum(lo*g,hi*g).sum())
    d = np.clip(np.rint(target*g/gain),lo,hi).astype(int)
    return d if abs(e-g@d)<abs(e) else np.zeros(3,dtype=int)


class Credit:
    def __init__(self):
        self.history = History()
        self.generic = History()
        self.generic.shared.w[:] = np.tile([0,.25,.5,.25,0,0,0,0],3)

    def begin(self):
        self.history.begin()
        self.generic.begin()
        self.errors = []
        self.pending = None

    def weights(self):
        return np.stack([self.history.shared.w,self.history.initial.w,
                         self.generic.shared.w,np.roll(self.history.shared.w,8)]).reshape(4,3,8)

    def observe(self,q):
        if self.pending is not None:
            self.errors.append((self.pending-(q-self.history.last))@LEVER)
        for m in (self.history,self.generic):
            m.observe(q)

    def accept(self,u):
        for m in (self.history,self.generic):
            m.accept(u)
        self.pending = (self.weights()*self.history.taps).sum(2)

    def decide(self,lo,hi):
        zero = np.zeros(3,dtype=int)
        if len(self.errors)<2:
            return np.tile(zero,(len(ORDER),1)),None
        residuals = self.errors[-1]+self.errors[-2]
        g = self.weights()[:,:,:2].sum(2)*STEP*LEVER
        learned = correct(residuals[0],g[0],lo,hi)
        opposite = correct(-residuals[0],g[0],lo,hi)
        raw = correct(residuals[0],g[0],lo,hi,raw=True)
        others = [correct(residuals[i],g[i],lo,hi) for i in (1,2,3)]
        mirror = -learned if ((lo<=-learned)&(-learned<=hi)).all() else zero
        edits = np.stack([zero,learned,opposite,raw,*others,mirror])
        return edits,dict(residual=residuals.tolist(),effect=(edits@g[0]).tolist())
