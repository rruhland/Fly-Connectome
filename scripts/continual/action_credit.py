"""CL286. Learn the tool effect without crediting every fault to the mount."""
import numpy as np
from .ground_wrist import Memory

ROLES = ('online','original','stop','direction','frozen','shuffle',
         'wins_at_test','faults_at_test','wins_all','faults_all')
SLOTS = dict(complete=(0,1,2),blank=(),missing_positive=(0,1),missing_negative=(0,2))


class Wrist(Memory):
    def __init__(self,practice,role):
        assert role in ROLES
        super().__init__(practice,role)

    def calibrate(self,images,forecast,outcomes,slots):
        values = images[:4,slots].ravel()
        if self.role=='shuffle':
            values = np.random.default_rng(281).permutation(values)
        for key,f,y in zip(values,np.repeat(forecast[:4],len(slots),axis=0),
                           outcomes[:4,slots].ravel(),strict=True):
            if self.role=='wins_all' and not y or self.role=='faults_all' and y:
                continue
            super().write(key,f,0,int(y))

    def choose(self,key):
        return (0,2,1)[np.argmax(self.read(key))]

    def write(self,key,forecast,action,award):
        if (self.role=='frozen' or self.role=='stop' and action or
            self.role.startswith('wins_') and not award or self.role.startswith('faults_') and award):
            return
        if self.role=='original' or not action and self.role!='direction':
            return super().write(key,forecast,action,award)
        if award and np.isfinite(key):
            p = self.practice.predict(forecast,'edge')[action]
            self.keys.append(key)
            self.evidence.append(np.log(p[:,award+1]/(1.-p[:,1])))
