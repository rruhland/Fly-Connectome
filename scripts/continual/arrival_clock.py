"""CL223. Learn camera prediction residuals from later inbound optical packets."""
from math import sqrt
import numpy as np

PLANE = -1.53


def flight(packet,bounced=False):
    x,y,z,vx,vy,vz = packet
    assert y>PLANE and vy<-.85
    elapsed = bounce = 0.
    for _ in range(360):
        drag = .13*sqrt(vx*vx+vy*vy+vz*vz)
        ax,ay,az = -drag*vx,-drag*vy,-9.81-drag*vz
        end = (PLANE-y)/vy
        if end<2/240:
            end = (PLANE-y)/(vy+.5*ay*end)
        hit = 1.
        if not bounced and vz<0 and z+(vz+.5*az/240)/240<=.78:
            gap = max(0.,z-.78)
            hit = 2*gap/(-vz+sqrt(max(0.,vz*vz-2*az*gap)))
        dt = min(1./240,end,hit)
        x += dt*(vx+.5*dt*ax)
        y += dt*(vy+.5*dt*ay)
        z += dt*(vz+.5*dt*az)
        vx,vy,vz = vx+dt*ax,vy+dt*ay,vz+dt*az
        elapsed += dt
        if dt==end:
            return np.array([x,z,elapsed,vx,vy,vz]),bounce
        if dt==hit:
            z,vx,vy,vz = .78,.88*vx,.88*vy,-.87*vz
            bounced,bounce = True,elapsed
    raise ValueError('no arrival')


def features(x):
    f,bounce = flight(x)
    raw = (np.asarray(x)-[0.,.1,1.4,0.,-4.5,-1.])/[.25,.05,.4,1.,1.,2.]
    prediction = (f-[0.,1.1,.4,0.,-3.5,.6])/[.25,.2,.10,1.,1.,1.5]
    return f,np.r_[1.,raw,prediction,bounce/.30]


def measurement(track):
    falling = rising = False
    for j,x in enumerate(track):
        if x is None:
            continue
        if x[4]>=-.85 or x[1]<=-1.44:
            return None
        falling |= x[5]<-.2
        rising |= falling and x[5]>.2
        if rising and x[1]<=-1.34:
            f = flight(x,True)[0]
            f[2] += j/60
            return j,f
    return None


class Memory:
    def __init__(self,size=14):
        self.cov = np.eye(size)
        self.coef = np.zeros((size,6))
        self.n = 0

    def predict(self,f,x):
        return f+x[:len(self.coef)]@self.coef

    def observe(self,f,x,y):
        key = x[:len(self.coef)]
        weight = self.cov@key
        gain = weight/(1+key@weight)
        self.coef += np.outer(gain,y-self.predict(f,x))
        self.cov -= np.outer(gain,weight)
        self.n += 1
