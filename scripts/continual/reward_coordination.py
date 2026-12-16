"""CL321. Learn a coordinated change to the terminal joint rate from legal bits."""
import numpy as np
from . import continual_arrival as prior
from .continual_arrival import Stream,write,table,control,servo,flight

STEP = .020
PERTURB = STEP*np.concatenate((np.eye(5),-np.eye(5)))
ROLES = ('earned','passive','reset','reverse','five','one','always','shuffle','scale','empirical')


def direction(x):
    return STEP*x/max(1.,np.linalg.norm(x))


def train(legal):
    contrasts = np.asarray(legal,int).reshape(-1,2,5)
    diffs = contrasts[:,0]-contrasts[:,1]
    shuffle = np.random.default_rng(321).choice([-1,1],diffs.shape)
    return dict(earned=direction(diffs.sum(0)),five=direction(diffs[:5].sum(0)),one=direction(diffs[0]),
                shuffle=direction((diffs*shuffle).sum(0)))


def commands(player,arm,h,streams,sign,model):
    f,d = table.forecast(player,h)
    moves = []
    for i,m in enumerate(streams):
        adjusted,theta = m.read(f,d)
        role = m.role
        aim,rate,t = prior.request(player,arm,h,f,adjusted,theta,
                                    'empirical' if role=='empirical' else 'passive',sign)
        if model is None:
            change = PERTURB[i]
        elif role in ('passive','empirical','reset'):
            change = 0.
        elif role=='always':
            change = model['earned']
        else:
            delta = .5*rate if role=='scale' else -model['earned'] if role=='reverse' else model[role]
            change = theta[1]/.08*delta
        moves.append(prior.movement(player,aim,rate+change,t,h['ref']))
    return np.stack(moves),f,d
