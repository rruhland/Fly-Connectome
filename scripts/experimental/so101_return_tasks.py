"""Persist separate task memories and use table tennis priors on a named return goal."""
from pathlib import Path
import numpy as np
from . import so101_online as table, tt1069_oriented_return as bounce
from .tt4_transfer_trial import _read,_write,_hash


class Player:
    """One direct interface. Explicit goal changes only at episode boundaries.

    The caller supplies estimated ball coordinates, encoders and references.
    Cameras and public score adapters are outside this class. The shared
    table tennis fits must be available in the repository.
    """
    def __init__(self,limits,center,rise,checkpoint=None):
        if isinstance(checkpoint,(str,Path)):
            checkpoint = _read(Path(checkpoint))
        self.table = table.OnlinePlayer(
            checkpoint['table'] if checkpoint else table.DEFAULT.parent/'after_confirmation.json')
        self.bounce = bounce.Oscillator(limits,center,rise)
        self.mode = 'table'
        if checkpoint and 'bounce' in checkpoint:
            m = checkpoint['bounce']
            self.bounce.e,self.bounce.g = float(m['e']),float(m['g'])
            self.bounce.bias = np.array(m['bias'],float)
            self.bounce.trials = int(m['trials'])
            if self.bounce.bias.shape!=(2,) or not np.isfinite([*self.bounce.bias,self.bounce.e,self.bounce.g]).all():
                raise ValueError('Invalid online response estimates')
            if checkpoint['prior']!=self.prior():
                raise ValueError('Table tennis priors have changed')

    @staticmethod
    def prior():
        return [_hash(f) for f in (bounce.T.A.MODEL,bounce.T.C.MODEL)]

    def checkpoint(self):
        return dict(table=self.table.checkpoint(),bounce=self.bounce.state(),prior=self.prior())

    def save(self,path):
        _write(Path(path),self.checkpoint())

    def begin(self,mode):
        if mode not in ('table','bounce'):
            raise ValueError('Unknown return goal')
        self.table.checkpoint()
        self.mode = mode
        if mode=='table':
            self.table.begin_point()
        else:
            self.bounce.reset()

    def step(self,optical,q,reference):
        model = self.table if self.mode=='table' else self.bounce
        return model.step(None if optical is None else np.asarray(optical,float),
                          np.asarray(q,float),np.asarray(reference,float))

    def on_return(self,side):
        if self.mode!='table':
            raise RuntimeError('Table award outside table play')
        return self.table.on_return(side)

    def on_arm_failure(self):
        if self.mode!='table':
            raise RuntimeError('Table fault outside table play')
        return self.table.on_arm_failure()
