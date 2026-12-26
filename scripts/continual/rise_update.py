"""CL1298. Causal update of a carried rebound estimate from rising marks."""
from math import exp, sqrt

import numpy as np


def feature(o,p,x,second):
    # The old opening encodes the estimated approach speed and time.
    incoming = o['rise']/o['ratio']
    lag = x['t']-p['time']
    dz = x['z']-.026
    energy = sqrt(max(0,x['vz']**2+19.62*dz))/incoming
    return np.array([1.,(incoming-2.1)/.2,(lag-.10)/.04,(dz-.045)/.025,
                     (x['vz']-.80)/.45,(energy-.58)/.15,float(second),
                     (x['vz']+9.81*(lag-.06))/incoming-.6])


def combine(prior,estimate,sigma):
    # A noisy observation under an unchanged prior or a broad alternative.
    def density(d,s):
        return exp(-.5*(d/s)**2)/s
    same = .75*density(estimate-prior,sqrt(.03**2+sigma**2))
    switch = .25*density(estimate-.63,sqrt(.16**2+sigma**2))
    gain = (same*.03**2/(.03**2+sigma**2)+switch)/(same+switch)
    return prior+gain*(estimate-prior)


def predict(model,prior,x):
    raw = np.clip(.63+x@model['w'],.4,.9)
    return float(raw),float(combine(prior,raw,model['sigma'][int(x[6])]))


def samples(r):
    first = None
    for i,t in enumerate(r['trace']):
        if not t['started'] or t['stopped'] or not t['opening']:
            continue
        o = t['opening']
        if first is None:
            first = t['effect']['request']
            count = 0
        if t['effect']['n']:
            return
        for x in t['obs']['samples']:
            if x and x['vz']>.05 and 0<x['t']-first['time']<.22:
                yield i,feature(o,first,x,count==1)
                count += 1
                if count==2:
                    return


def train(rows):
    z,y = [],[]
    for r in rows:
        lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
        if lesson is not None:
            for _,x in samples(r):
                z.append(x)
                y.append(lesson-.63)
    a = np.array(z)
    w = np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@y)
    # Estimate observation noise with analytic leave-one-out errors and a floor.
    H = a@np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T)
    err = (a@w-y)/(1-np.diag(H))
    return dict(w=w.tolist(),sigma=[max(.035,float(np.mean(err[a[:,6]==k]**2)**.5)) for k in (0,1)],
                n=len(y))
