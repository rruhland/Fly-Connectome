"""CL283. Use the visually predicted tool effect before seeing the next award."""
from copy import deepcopy
import numpy as np
from . import edge_score as vision
from .ground_score import tool

ROLES = ('online','frozen','unprepared','stock','surface','plain','symmetric','extended',
         'two','shuffle','forget','fixed','informed')


def train(files):
    p,x,y,f,_,v,ids,panels,_,a,_,b = vision.load(files)
    priors = {}
    for k in ROLES:
        n = {'unprepared':0,'extended':52}.get(k,4)
        mode = {'symmetric':'cold','two':'two','shuffle':'shuffle'}.get(k,'edge')
        priors[k] = vision.fit(p,x,y,f,a,mode,n)
    return p,priors,ids,panels,b,v[:,:,3]


class Controller:
    def __init__(self,practice,prior,role):
        self.role = role
        self.wrist = deepcopy(prior)
        self.plain = tool.Memory(practice,'full')

    def choose(self,key,f,supplied=None):
        if self.role=='informed':
            assert supplied is not None
            return supplied
        assert supplied is None
        if self.role in ('stock','surface'):
            return 0
        if self.role=='plain':
            a,self.likelihood = self.plain.choose(f)
            return a
        pred = self.wrist.read(key)
        effect = int(tool.STEPS[np.argmax(pred)])
        return int(np.flatnonzero(tool.STEPS==-effect).item())

    def write(self,key,f,a,award):
        if self.role=='plain':
            self.plain.observe([(self.likelihood,award)])
        elif self.role not in ('stock','surface','informed','frozen'):
            self.wrist.write(key,f,a,award)
