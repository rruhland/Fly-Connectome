"""CL1316. Evaluation only. Reconstruct forked encoder reads at 30 Hz."""
import json
import numpy as np
from . import fast_impact
from .cross_axis import STEP


class Probe:
    def __init__(self):
        self.wave = np.asarray(fast_impact.constants()['wave'])
        self.gain = np.asarray(json.loads(fast_impact.FIT.read_text())['fits']['elbow'])

    def measure(self,g,sign,origin,requested):
        # Each activation starts after the held prefix. No old commands in flight.
        order = [1,0,2] if fast_impact.base.play.job.run.alternate(g) else [0,1,2]
        gains = self.gain[order]
        x = np.asarray(requested)
        changes = np.diff(x,axis=0,prepend=[origin])
        impulses = np.diff(gains,axis=1,prepend=np.zeros((3,1)))
        increments = np.array([np.convolve(c,w)[:len(x)] for c,w in zip(changes.T,impulses)]).T
        out = origin*gains[:,-1]+np.cumsum(increments,axis=0)-.96*increments
        travel = 0.
        onset = -100.
        polarity = 0.
        for i,delta in enumerate(changes[:,0]):
            if delta*travel<=0:
                if abs(travel)>=4*STEP and (i+.21-onset)*1000/30>=self.wave[-1,0]:
                    onset = i+.21
                    polarity = sign*np.sign(travel)
                travel = 0.
            travel += delta
            age = (i+1-onset)*1000/30
            if age<self.wave[-1,0]:
                out[i] += polarity*np.array([np.interp(age,self.wave[:,0],w) for w in self.wave.T[1:]])
        return out

    def trials(self,g,row):
        trace = [t for t in row['trace'] if t['started']]
        if not trace:
            return
        origin = np.array(row['prefix']['origin'][1:4])
        u = np.array([t['issued'][1:4] for t in trace])
        q = np.array([t['encoder'] for t in trace])
        y = self.measure(g,row['sign'],origin,u)
        expected = [t['measured'][1:4] for t in trace[1:]]
        np.testing.assert_allclose(y[:-1],expected,rtol=0,atol=1.e-9)
        np.testing.assert_allclose(np.rint(y[:-1]/STEP)*STEP,q[1:],atol=1.e-9)
        probes = {}
        for i,t in enumerate(trace):
            o = t.get('opening')
            if not o or not t['readout'] or t['stopped']:
                continue
            h = 30*(o['time']-.5-t['obs']['now'])
            if i and not 2<=h<=5:
                continue
            alternatives = np.array([u[i],u[i-1] if i else origin])
            branches = np.repeat(alternatives[:,None,:],4,axis=1)
            def target(action):
                b = self.measure(g,row['sign'],origin,np.vstack([u[:i],action]))
                return np.rint(b[-1]/STEP)*STEP-q[i]
            probes[i] = (branches-origin,np.array([target(b) for b in branches]),np.array(t['readout']['weights']))
            if i:
                break
        return u-origin,q-q[0],probes
