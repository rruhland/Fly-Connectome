"""CL1995. Continual anticipation from two public views and a later public label."""
import numpy as np

from . import rival_rgb_fit as legacy

ODD=(0,3)
EVEN=(1,2,4,5)
CENTER=np.array([0.,1.,.46,0.,-2.8,0.])
REG=5.


def describe(ball,blade):
    if len(ball)!=5 or len(blade)!=5:
        raise ValueError("expected five reads")
    available=[e for e in ball if e is not None]
    frames=[(t,e) for t,e in enumerate(blade[:3]) if e is not None and
            202<=e[0]<=438 and 30<=e[3]<=53]
    if not frames or not available:
        return None
    x,y,z,u,v,w=available[-1]
    i,prior=frames[0]
    j,a=frames[-1]
    steps=max(1,j-i)
    dx,dy,dr=(np.array(a[:3])-prior[:3])/steps
    cx,cy,slope,width,thick,error,area=a
    # A clipped excursion still conveys direction. Errors and thickness
    # distinguish compact blades from edge-on or distorted views.
    odd=np.array([x/.18,u/.64,(x+.52*u)/.38,(cx-319.5)/16.,slope/.11,
                  dx/5.,dr/.012])
    even=np.array([(y+.74)/.14,(z-1.56)/.12,(v-2.7)/.65,(w-.5)/.9,
                   (cy-96.)/21.,dy/5.,(width-42.)/2.,(thick-10.)/6.,
                   (error-.4)/.45,(area-550.)/280.,(j-1.5)*2.,float(j==i)])
    if not (np.isfinite(odd).all() and np.isfinite(even).all()):
        return None
    return np.clip(odd,-4.,4.),np.clip(even,-4.,4.)


def design(pair):
    """Fixed odd and even bases avoid storing or re-creating mirrored trajectories."""
    odd,even=pair
    def powers(x):
        return np.outer(x,x)[np.tril_indices(len(x))]
    signed=np.r_[odd,.32*np.outer(odd,even).ravel()]
    invariant=np.r_[1.,even,np.abs(odd),.30*powers(odd),.30*powers(even)]
    return signed,invariant


class Learner:
    """Two square-root-free ridge systems. Efficient rank-one online writes."""
    def __init__(self,examples):
        inputs,targets=zip(*examples,strict=True)
        x,y=zip(*(design(q) for q in inputs),strict=True)
        self.w=[]
        self.inv=[]
        self.n=0
        residual=np.array(targets)-CENTER
        for data,indices in ((x,ODD),(y,EVEN)):
            a=np.asarray(data)
            h=a.T@a+REG*np.eye(a.shape[1])
            self.w.append(np.linalg.solve(h,a.T@residual[:,indices]))
            self.inv.append(np.linalg.inv(h))

    def predict(self,pair):
        answer=CENTER.copy()
        for x,idx,w in zip(design(pair),(ODD,EVEN),self.w,strict=True):
            answer[list(idx)]+=x@w
        return answer

    def observe(self,pair,estimate):
        residual=np.asarray(estimate)-CENTER
        if residual.shape!=(6,) or not np.isfinite(residual).all():
            raise ValueError("non-finite arrival")
        for x,idx,w,h in zip(design(pair),(ODD,EVEN),self.w,self.inv,strict=True):
            v=h@x
            gain=v/(1.+x@v)
            w+=np.outer(gain,residual[list(idx)]-x@w)
            h-=np.outer(gain,v)
        self.n+=1
