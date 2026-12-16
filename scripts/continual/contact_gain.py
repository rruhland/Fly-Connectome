"""CL319. Infer impact response from a visible reversal and achieved motion."""
import numpy as np
from .impact_readout import flight

COEFFICIENTS = np.array([1.5,1.65,1.8,1.9,2.])
PRIOR = np.array([.02,.05,.18,.55,.20])


class Observer:
    def __init__(self):
        self.p = PRIOR.copy()
        self.first = self.mean = 1.9
        self.count = 0

    def read(self):
        return dict(bank=float(self.p@COEFFICIENTS),fixed=1.90,simple=1.8,first=self.first,mean=self.mean)

    def write(self,approach,jump):
        self.count += 1
        residual = jump-approach*COEFFICIENTS
        scale = .10+.04*approach
        density = np.exp(-.5*(residual/scale)**2)+.025*np.exp(-.5*(residual/1.5)**2)
        w = self.p*density
        self.p = .95*w/w.sum()+.05*PRIOR
        if self.count==1:
            self.first = self.read()['bank']
        self.mean += (float(np.clip(jump/approach,1.,2.))-self.mean)/self.count


def detect(optics,poses,age):
    """Age in seconds accounts for velocity from two adjacent positions."""
    packets = [(i,np.asarray(x)) for i,x in enumerate(optics) if x is not None]
    last = -100
    for j,(i,x) in enumerate(packets):
        if i<1 or i-last<9:
            continue
        center = poses[i,:3]
        offset = x[:3]-center
        if np.linalg.norm(offset)>.24:
            continue
        side = np.sign(poses[i,3:]@offset)
        n = side*poses[i,3:]
        v = flight(x[3:],age)
        if v@n>-.60:
            continue
        d = (poses[i]-poses[i-1])*60
        speed = d[:3]@n-side*d[3:]@offset
        close = speed-v@n
        if close<.5:
            continue
        seconds = (offset@n-.026)/close
        if not -.006<=seconds<=.050:
            continue
        t = i+seconds*60
        # Retain the latest approach observation before the sign change.
        if j+1<len(packets) and packets[j+1][0]<=t+.3 and packets[j+1][1][3:]@n<-.60:
            continue
        post = [(l,z) for l,z in packets[j+1:j+13] if t+.75<l<t+11 and z[3:]@n>.5]
        if len(post)<2:
            continue
        # Estimate surface motion strictly through the last whole tick at arrival.
        h = max(1,int(t))
        a = poses[h]
        d = (a-poses[h-1])*60
        face = a+(t-h)*d/60
        n = side*face[3:]/np.linalg.norm(face[3:])
        rel = x[:3]+v*seconds-face[:3]
        if np.linalg.norm(rel)>.14:
            continue
        speed = d[:3]@n-side*d[3:]@rel
        incoming = flight(v,seconds)@n
        if speed-incoming<.5:
            continue
        outgoing = np.median([flight(z[3:],.010+age-(l-t)/60)@n for l,z in post[:5]])
        last = t
        yield dict(t=t,read=post[:5][-1][0],speed=speed,incoming=incoming,outgoing=outgoing,n=n)
