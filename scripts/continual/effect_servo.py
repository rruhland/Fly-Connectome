"""CL320. Express a desired ball velocity as an effect on the blade."""
import numpy as np
from . import continual_arrival as prior
from .continual_arrival import Stream,write,table,flight,servo,control

ROLES = ('project','frozen','zero','unshifted','empirical','reset')


def effect(incoming,outgoing,factor):
    jump = outgoing-incoming
    magnitude = np.linalg.norm(jump)
    n = jump/magnitude
    return n,n@incoming+magnitude/factor


def project(practiced,n,speed,jac,offset,side):
    # Local velocity at the impact point includes motion from rotation.
    axis = n@jac[:3]-side*offset@jac[3:]
    missing = speed/60.-axis@practiced
    return practiced+axis*missing/(axis@axis+1.e-8)


def request(player,arm,h,f,adjusted,theta,role,sign,shift):
    if role in ('empirical','reset'):
        return prior.request(player,arm,h,f,adjusted,theta,role,sign)
    path,bank = table.motor.path,player.params
    j,q,t = path.retrieve(bank,adjusted,np.r_[h['q'][:5],h['ref'][:5]],'metric')
    x,v,_ = path.project(adjusted,bank['x'][[j],1])
    n,speed = effect(v[0],flight.goal(x[0],sign,'gravity'),1.90)
    normal = arm.pose(q)[0,3:]
    normal *= np.sign(normal[1])
    change = bank['readout'][j,:,3:]@(n-normal*(normal@n))
    aim = q+np.clip(change[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
    pose = arm.pose(aim)[0]
    offset = x[0]-pose[:3]
    if role!='unshifted':
        offset -= shift
    rate = np.zeros(5) if role=='zero' else bank['rate'][j]
    return aim,project(rate,n,speed,arm.tangent(aim),offset,np.sign(pose[3:]@n)),t


def commands(player,arm,h,streams,sign,shift):
    f,d = table.forecast(player,h)
    rates = []
    for m in streams:
        adjusted,theta = m.read(f,d)
        if m.role=='frozen':
            adjusted,theta = f,np.zeros(2)
        target = request(player,arm,h,f,adjusted,theta,m.role,sign,shift)
        rates.append(prior.movement(player,*target,h['ref']))
    return np.stack(rates),f,d
