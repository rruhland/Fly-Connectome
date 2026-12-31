"""Direct recurrent pitch response. No evaluator, absolute time or interlock inputs."""
from math import tanh
from . import face_lesson96 as previous

N = 12
WIDTH = previous.W+3*N


def advance(history, h, v, y, ref, rate, q, dq):
    clip, mean = previous.clip, previous.avg
    z = clip((h-.065)/.10)
    a = clip(v/1.4)
    movement = clip(mean(dq)/5.)
    delta = clip((mean(ref)-mean(q))/14.)
    u = clip(mean(rate)/6.)
    x = (z, a, z*a, delta, u, movement, clip(y/.014), abs(a),
         (rate[0]-rate[2])/10., z*delta, a*u, a*movement)
    return [tanh(.63*history[i]+.37*history[(i+3)%N]-.52*history[(i+9)%N]+.64*x[i])
            for i in range(N)]


class Drive(previous.Drive):
    def __init__(self, skill):
        super().__init__(skill)
        self.hidden = [0.]*N
        self.projection = skill.projection

    def read(self,h,v,y,t,fresh,ref,u,q,dq):
        self.hidden = advance(self.hidden,h,v,y,ref,u,q,dq)
        original = self.memory.w
        w = original.copy()
        for k in range(3):
            for j,signal in enumerate(self.hidden):
                w[k*16] += self.projection[k*N+j]*signal
        self.memory.w = w
        try:
            return super().read(h,v,y,t,fresh,ref,u,q,dq)
        finally:
            self.memory.w = original


class Skill(previous.Skill):
    def __init__(self, weights, mode="carry"):
        if len(weights)!=WIDTH or not all(map(previous.isfinite,weights)):
            raise ValueError("invalid pitch readout")
        super().__init__(weights[:48],mode)
        self.projection = list(map(float, weights[48:]))

    def start(self):
        return Drive(self)
