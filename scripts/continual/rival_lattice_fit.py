"""CL1976. A direct residual from earlier successful and failed joint movements."""
import numpy as np


def feature(f,ref,q,code):
    d = np.sign(f[0])
    sym = np.array([d,1.,1.,1.,d])
    return np.r_[np.array([d,1.,1.,d,1.,1.])*f/[.051,.044,.085,.44,.82,.75],
                 d*.46,(ref+[0.,0.,0.,0.,.72])*sym/.65,
                 (q[1]-ref)*sym/.16,(q[1]-q[0])*sym/.075,
                 (code[:5]-ref)*sym/.52,code[5:10]*sym/.059]


def evidence(legal,end,landing,noise,jerk):
    # These are practice labels. No proxy velocities are needed after practice.
    radius = end[:,0]
    touched = end[:,1]>0
    target = np.column_stack((-1.75*end[:,5],4.79-.55*end[:,4],np.full(len(end),3.92)))
    error = np.clip((end[:,2:5]-target)/[1.,.53,.92],-3.,3.)
    loss = np.minimum(np.sum(error*error,axis=1),12.)*.25 + (radius/.055)**2
    interior = np.sum(((landing[:,:2]-[0.,.64])/[.71,.69])**2,axis=1)
    score = (2.*legal + touched - .7*loss - .7*legal*interior - 1.5*jerk)
    weights = np.exp((score-score.max())*1.48-.065*np.sum(noise**2,axis=1))
    good = np.average(noise,axis=0,weights=weights)
    y = np.column_stack((error,radius/.034))
    # Estimate the local effect of one joint movement from paired probes.
    x = np.column_stack((np.ones(len(y)),noise))
    w = .18+.82*touched
    b = np.linalg.solve(x.T@(x*w[:,None])+np.diag([0.]+[3.]*11),x.T@(w[:,None]*y))
    j = b[1:]
    drive = -j@np.linalg.solve(j.T@j+.16*np.eye(4),b[0])
    drive /= max(1.,np.linalg.norm(drive)/2.7)
    return np.stack((good,drive))


class Readout:
    def __init__(self,bank,omit=None):
        keep=np.ones(len(bank["x"]),bool) if omit is None else bank["games"]!=omit
        self.x,self.y=bank["x"][keep],bank["y"][keep]

    def read(self,f,ref,q,code):
        d = self.x-feature(f,ref,q,code)
        w = np.exp(-.20*np.sum(d**2,axis=1))
        avg = np.einsum("a,abc->bc",w,self.y)/max(.5,w.sum())
        b = np.column_stack((np.ones(len(w)),d))
        fit = np.linalg.solve(b.T@(b*w[:,None])+np.diag([.6]+[2.5]*d.shape[1]),np.eye(b.shape[1])[0])
        local = np.einsum("a,abc->bc",w*(b@fit),self.y)
        return np.clip(np.vstack((avg,local)),-1.2,1.2)


def build(p):
    x=np.array([feature(*row) for row in zip(*(p[k] for k in ("f","ref","q","code")),strict=True)])
    y=np.array([evidence(*row) for row in zip(*(p[k] for k in ("legal","exit","landing","z","jerk")),strict=True)])
    return dict(x=x,y=y,games=p["key"][:,0])
