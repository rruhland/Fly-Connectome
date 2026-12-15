"""CL242. Fixed joint readout, optionally plastic optical predictor."""
from pathlib import Path
import numpy as np
from . import arrival_motor as prior,pose_recall as path
from .arrival_motor import cam

ROOT = Path('artifacts/cl242_recall_games')
BANK = ROOT/'motor.npz'


class Motor(prior.Motor):
    def __init__(self,online=True):
        super().__init__(online,BANK)
        self.params['limits'] = self.limits

    def choose(self,packet,q,ref):
        f,x = cam.features(packet)
        forecast = self.observer.predict(f,x)
        commands,j = path.issue(self.params,forecast,np.r_[q[:5],ref[:5]],'metric',46)
        self.pending = f,x,[np.asarray(packet).copy()]
        return commands,j,forecast
