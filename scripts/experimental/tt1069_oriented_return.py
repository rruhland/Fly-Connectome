"""Return a falling ball by oscillating in the local normal coordinates."""
import numpy as np
from . import tt1067_return_skill as T


def lag(motion,axis,rate):
    # Complex sinusoidal response of the earlier learned TT653 encoder model.
    # q_next - q = [q, q-prev, ref-q, ref_next-ref] @ motion
    p = np.exp(1j*rate/60)
    a,b,c,d = np.split(motion,4)
    mat = (p-1)*np.eye(5)-a.T-b.T*(1-1/p)+c.T
    gain = axis@np.linalg.solve(mat,(c.T+(p-1)*d.T)@axis)/(axis@axis)
    return float(np.clip(-np.angle(gain)/rate,0,.075))


class Oscillator(T.KeepUp):
    def reset(self):
        super().reset()
        self.drive = None

    def adapt(self):
        super().adapt()
        if self.online:
            self.bias *= .5

    def update(self,x):
        if x is None:
            return
        if len(self.h)>=3 and x[5]>.20 and self.h[-1][3]-min(v[3] for v in self.h[-3:])<.012:
            p,v = T.ballistic(self.h[-9:],self.g)
            if v[2]<-.45:
                self.before = (v[2],p,int(self.h[-1][0]))
                self.h = []
        self.h.append([self.t,*x[:3]])
        if len(self.h)==6 and self.before is not None:
            self.adapt()
        if self.online and len(self.h)==10:
            z = np.asarray(self.h)
            a = -2*np.polyfit((z[:,0]-self.t)/60,z[:,3],2)[0]
            if 5<a<15:
                self.g += .55*(a-self.g)

    def step(self,x,q,ref):
        self.t += 1
        if self.start is None:
            self.start = np.array(q[:5])
            j = self.arm.tangent(self.start)
            self.inverse = np.linalg.pinv(j[[0,3,4]])
            axis = self.inverse[:,2]
            self.lever = j[2]@axis
            self.delay = lag(self.arm.motion,axis,np.pi*np.sqrt(self.g/(2*self.rise)))
            self.drive = self.start.copy()
        self.memory.append(self.arm.pose(q)[0])
        self.update(x)
        if len(self.h)>=4:
            p,v = T.ballistic(self.h[-10:],self.g)
            aim = np.sqrt(2*self.g*self.rise)
            base = self.center[2]+.026
            t = T.crossing(p,v,base,self.g)
            speed = max(.5,self.g*t-v[2])
            point = p[:2]+v[:2]*t
            desired = (self.center[:2]-point)/(2*aim/self.g)
            tilt = np.clip((desired-v[:2])/(aim+speed)+self.bias,-.10,.10)
            t = T.crossing(p,v,base+self.lever*tilt[1],self.g)
            self.last = t+self.h[-1][0]/60,point,tilt,speed,aim
        if self.last is not None:
            at,point,tilt,speed,aim = self.last
            phase = self.t/60+self.delay-at
            omega = np.pi*self.g/aim
            impulse = np.clip((aim-self.e*speed)/(1+self.e),-.04,.38)
            wave = impulse/omega*np.sin(np.clip(phase*omega,-np.pi,np.pi/2))
            cmd = np.r_[np.clip(point[0]-self.center[0],-.05,.05)*.5,
                        tilt[0],tilt[1]+wave/self.lever]
            self.drive = self.start+self.inverse@cmd
        self.trim = np.clip(.985*self.trim+.015*(ref[:5]-q[:5]),-.009,.009)
        u = (np.clip(self.drive+self.trim,self.lo,self.hi)-ref[:5])/self.stride
        return np.r_[np.clip(u,-.35,.35),0.]
