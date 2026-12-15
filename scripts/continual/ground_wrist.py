"""CL281. Associate an image with the effect of a tool via observed awards."""
import numpy as np

WIDTH = .05


class Memory:
    def __init__(self,practice,role):
        self.practice = practice
        self.role = role
        self.keys = []
        self.evidence = []

    def write(self,value,forecast,action,award):
        if (not np.isfinite(value) or self.role=='none' or
            self.role=='wins' and not award or self.role=='faults' and award):
            return
        likelihood = self.practice.predict(forecast,self.role)[action,:,award+1]
        self.keys.append(value)
        self.evidence.append(np.log(likelihood))

    def read(self,value):
        if not len(self.keys) or not np.isfinite(value):
            return np.full(3,1/3.)
        distance = (np.asarray(self.keys)-value)/WIDTH
        weight = np.ones(len(distance)) if self.role=='global' else np.exp(-.5*distance**2)
        score = weight@np.asarray(self.evidence)
        prob = np.exp(score-score.max())
        return prob/prob.sum()
