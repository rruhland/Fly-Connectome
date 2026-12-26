"""Adapt candidate responses on a short prefix of ordinary joint movement."""
import numpy as np

from . import setup_match
from .cross_axis import STEP,Response


def learn(u,q,bank,covariance):
    choice = setup_match.evaluate(u,q,bank)
    models = {k:Response(dict(mean=w.ravel(),P=covariance),'ordinary') for k,w in bank.items()}
    taps = np.zeros((3,8))
    for delta,y in zip(np.diff(u[:-1],axis=0,prepend=np.zeros((1,3))),np.diff(q,axis=0),strict=True):
        taps[:,1:] = taps[:,:-1].copy()
        taps[:,0] = delta
        for m in models.values():
            m.update(taps,y)
    loss = np.array([choice['loss'][k] for k in models])
    p = np.exp(-(loss-loss.min())/STEP)
    p /= p.sum()
    w = np.array([m.w for m in models.values()])
    weights = dict(table=models['reference'].w,personal=models['mean'].w,closest=models[choice['expanded']].w,
                   uniform=w.mean(axis=0),soft=p@w)
    return weights,dict(choice,probability=dict(zip(models,p.tolist(),strict=True)))
