"""CL386. Shared lookup work and batched per-cycle commands for CL384."""
import numpy as np
from . import live_consensus as live
from .live_consensus import policy,ensemble


def recall(bank,limits,arm,shift,f,theta,current,sign):
    ids = ensemble.order(bank,f,current)
    path = policy.table.motor.path
    e,_,t = path.differences(bank,f)
    goals = []
    for j in ids:
        delta = np.clip(bank['readout'][j]@e[j],-1.5*path.SCALES,1.5*path.SCALES)
        q = bank['goal'][j]+delta[:5]
        clock = float(60*(t[j]+delta[5]))
        x,v,_ = path.project(f,bank['x'][[j],1])
        n = arm.pose(q)[0,3:]
        n *= np.sign(n[1])
        direction = policy.flight.goal(x[0],sign,'gravity')-v[0]
        direction /= np.linalg.norm(direction)
        turn = bank['readout'][j,:,3:]@(direction-n*(n@direction))
        aim = q+np.clip(turn[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
        rate = bank['rate'][j].copy()
        if theta[1]:
            rate += policy.control.adjustment(bank,j,f,arm)[1]*(theta[1]/.08)
        dx = ensemble.center.change(arm,shift,f,aim,rate,clock,limits,sign)[-1]
        goals.append((aim+dx[:5],rate,clock+dx[5]))
    return ids,goals


def batch(ref,goal,velocity,deadline,tick,limits):
    stride,lo,hi = limits[:,:5]
    h = deadline-tick-2.
    gap = goal-ref-h*velocity
    rate = velocity+gap*(2./np.maximum(2.,h+1.))
    command = np.clip(rate/stride,-.8,.8)
    command[tick>=np.ceil(deadline[:,0]+2.)] = 0.
    return np.clip(ref+stride*command,lo,hi),np.partition(command,2,axis=0)[2]


class Player(live.Player):
    def cue(self,h,sign):
        self.f,self.d = policy.table.forecast(self.bank,h)
        _,self.theta = self.memory.read(self.f,self.d)
        adjusted = self.f+self.d@self.theta
        self.ids,self.goals = recall(self.bank.params,self.bank.limits,self.arm,self.shift,adjusted,
                                    self.theta,h['q'],sign)
        self.aim,self.rate,times = map(np.stack,zip(*self.goals))
        self.clock = float(np.median(times))
        self.deadline = times[:,None]
        self.nominal = np.tile(h['ref'][:5],(len(self.goals),1))
        self.track = []
        self.observed = False

    def command(self,x,q,reference):
        tick = len(self.track)
        self.track.append(x)
        if not self.observed:
            sample = live.game.game.motor.cam.measurement(self.track)
            if sample is not None:
                assert tick==sample[0]
                self.memory.write(self.f,self.d,sample[1],None)
                self.observed = True
        if tick>=46:
            return np.zeros(5)
        self.nominal,cmd = batch(self.nominal,self.aim,self.rate,self.deadline,tick,self.bank.limits)
        return cmd


def player(arm,role):
    assert role in live.ROLES
    agent = live.game.source.Rally(arm,False)
    agent.player = Player(arm,role)
    return agent
