"""CL322. Infer the leading direction of useful rate differences."""
import numpy as np
from . import continual_arrival as prior
from .continual_arrival import Stream,write,table,control,servo,flight

ROLES = ('pan','constant','shuffle','no_pan','practiced','scale','empirical','passive')


def fit(pan,delta):
    pan,delta = np.asarray(pan),np.asarray(delta)
    scale = np.linalg.norm(delta,axis=1)
    assert np.min(scale)>0
    direction = delta/scale[:,None]
    v = np.linalg.svd(delta,full_matrices=False)[2][0]
    v *= np.sign(v@delta.sum(0))
    def regress(x):
        a = np.column_stack((np.ones(len(x)),x))
        return np.linalg.solve(a.T@a+np.diag([0.,.1]),a.T@direction[:,0])
    return dict(v=v,pan=regress(pan),shuffle=regress(np.random.default_rng(322).permutation(pan)))


def change(model,role,pan,rate):
    if role=='scale':
        return .5*rate
    v = rate.copy() if role=='practiced' else model['v'].copy()
    if role in ('pan','shuffle'):
        v[0] = np.array([1.,pan])@model[role]
    if role=='no_pan':
        v[0] = 0.
    return .020*v/max(np.linalg.norm(v),1.e-8)


def commands(player,arm,h,streams,sign,model):
    f,d = table.forecast(player,h)
    moves = []
    for m in streams:
        adjusted,theta = m.read(f,d)
        role = m.role
        aim,rate,t = prior.request(player,arm,h,f,adjusted,theta,
                                    'empirical' if role=='empirical' else 'passive',sign)
        if role not in ('passive','empirical'):
            rate += theta[1]/.08*change(model,role,h['q'][0],rate)
        moves.append(prior.movement(player,aim,rate,t,h['ref']))
    return np.stack(moves),f,d
