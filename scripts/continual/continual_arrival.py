"""CL310. Change the requested timing, posture and speed from earlier optical errors."""
import numpy as np
from . import surface_memory as table, range_control as control
from . import arrival_feedback as servo, flight_goals as flight

ROLES = ('carry','passive','reset','last','first','mean','reverse','wins','faults','empirical','middle')


class Stream:
    def __init__(self,role):
        self.role = role
        self.memory = table.Memory()
        self.mean = np.zeros(6)

    def write(self,f,design,label,legal):
        role = self.role
        if role in ('reset','middle') or (role=='first' and self.memory.n):
            return
        if (role=='wins' and not legal) or (role=='faults' and legal):
            return
        if role=='last':
            self.memory = table.Memory()
        error = label-f
        self.memory.write(design,error)
        self.mean += (error-self.mean)/self.memory.n

    def read(self,f,design):
        theta = np.linalg.solve(self.memory.precision,self.memory.total)
        if self.role=='reverse':
            theta = -theta
        if self.role=='middle':
            theta = np.array([-.05,.04])
        return f+(self.mean if self.role=='mean' else design@theta),theta


def request(player,arm,h,f,adjusted,theta,role,sign):
    bank,path = player.params,table.motor.path
    j,q,clock = path.retrieve(bank,adjusted,np.r_[h['q'][:5],h['ref'][:5]],'metric')
    depth = bank['x'][[j],1]
    x,v,_ = path.project(adjusted,depth)
    _,before,_ = path.project(f,depth)
    n = arm.pose(q)[0,3:]
    n *= np.sign(n[1])
    desired = flight.goal(x[0],sign,'gravity')-v[0]
    desired /= np.linalg.norm(desired)
    delta = bank['readout'][j,:,3:]@(desired-n*(n@desired))
    aim = q+np.clip(delta[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
    rate = bank['rate'][j].copy()
    if role=='empirical':
        rate += control.adjustment(bank,j,adjusted,arm)[1]*(theta[1]/.08)
    elif role!='passive':
        # v_out = (1+e)*v_face - e*v_in along the normal.
        speed = (.935/1.935)*((v[0]-before[0])@desired)
        axis = control.lever(arm,aim,desired,x[0])
        rate += (speed/60.)*axis/(axis@axis+1.e-8)
    return aim,rate,float(clock)


def movement(player,aim,rate,clock,initial):
    ref = np.array(initial[:5])
    limits = player.limits
    stride,lo,hi = limits[:,:5]
    motor = servo.Servo('fixed',limits)
    u = np.zeros((46,5))
    for i in range(min(46,int(np.ceil(clock+2)))):
        # Reference feedback only. The fixed-lag motor never reads encoders.
        u[i],_ = motor.step(None,ref,aim,rate,clock-i)
        ref = np.clip(ref+stride*u[i],lo,hi)
    return u


def decisions(player,arm,h,streams,sign):
    f,d = table.forecast(player,h)
    rates = []
    for model in streams:
        adjusted,theta = model.read(f,d)
        goal = request(player,arm,h,f,adjusted,theta,model.role,sign)
        rates.append(movement(player,*goal,h['ref']))
    return np.stack(rates),f,d


def write(streams,signs,f,d,label):
    for m,side in zip(streams,signs,strict=True):
        m.write(f,d,label,side!=0)
