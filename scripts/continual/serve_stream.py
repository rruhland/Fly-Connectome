"""CL254. A one-shot gate seeing only current ball estimates, joints and references."""
from pathlib import Path
import numpy as np
from . import recall_motor as motor, serve_risk as risk

ROOT = Path('artifacts/cl254_serve_stream')
BANK = ROOT/'precedents.npz'


class Gate:
    def __init__(self,enabled=True):
        self.player = motor.Motor(False)
        self.risk = risk.Risk('nearest')
        with np.load(BANK,allow_pickle=False) as f:
            for x,y in zip(f['features'],f['legal'],strict=True):
                self.risk.add(x,bool(y))
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.armed = self.closed = False
        self.count = 0
        self.neighbor = self.tape = self.source = None

    def command(self,x,q,ref):
        if self.closed:
            return
        if self.neighbor is None and x is not None and x[4]<-.85:
            if x[1]>.15:
                self.armed = True
            elif self.armed:
                f = self.player.observer.predict(*motor.cam.features(x))
                use,ids,_ = self.risk.decide(self.risk.features(x,f,q))
                self.neighbor = ids[0]
                if use and self.enabled:
                    self.tape,self.source,_ = self.player.choose(x,q,ref)
        if self.tape is not None:
            if self.count>=len(self.tape):
                raise RuntimeError('opening motion expired before onset')
            self.count += 1
            return np.r_[self.tape[self.count-1],0.]

    def onset(self):
        self.closed = True
        if self.tape is not None:
            if not 1<=self.count<=14:
                raise RuntimeError('opening cue outside verified lead')
            return self.tape[self.count:self.count+32].copy()
