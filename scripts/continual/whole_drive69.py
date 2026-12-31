"""Fit a rate readout with censored targets at acceleration and travel limits."""
import numpy as np


def censored(x,y,confidence,low,high,damping=.70):
    """A label at the bound does not reveal the unbounded drive."""
    if not (len(x)==len(y)==len(confidence)==len(low)==len(high)):
        raise ValueError("number of observations")
    if not ((y>=low).all() and (y<=high).all() and (confidence>0.).all()):
        raise ValueError("rate outside demonstrated interval")
    a=x*3.7
    eye=np.eye(a.shape[1])*damping
    def solve(w):
        lhs=a.T*w
        return np.linalg.solve(lhs@a+eye,lhs@y)
    fit=solve(confidence)
    for _ in range(14):
        residual=a@fit-y
        free=((y==high)&(residual>=0.))|((y==low)&(residual<=0.))
        weight=np.where(free,.035,1.)*confidence
        new=solve(weight)
        fit=.58*new+.42*fit
    return fit


def regress(angles,x,y,low,high,confidence):
    """A bank of stable readouts from different input-driven recurrent responses."""
    a,b=x.shape[:2]
    phase=.765+.32*np.tanh(angles[:,0])
    length=1.30+.50*np.tanh(angles[:,1])
    c,s=np.cos(phase)*length,np.sin(phase)*length
    drive=x[:,:,0,:][:,:,[0,1,2,4,5,8,13,14]].reshape(-1,8)
    drive=drive.copy()
    drive[:,4]=x[:,:,0,5].reshape(-1)
    drive[:,5]=x[:,:,0,8].reshape(-1)
    stim=(.37*drive@angles[:,2:18].reshape(-1,8).T).reshape(a,b,len(angles),2)
    response=[]
    state=np.zeros((a,len(angles),2))
    for k in range(b):
        left=state[:,:,0]*c-state[:,:,1]*s
        right=state[:,:,1]*c+state[:,:,0]*s
        state=np.tanh(np.stack([left,right],axis=2)+stim[:,k])
        response.append(state)
    z=np.stack(response,axis=1)
    rates=np.zeros((len(angles),72))
    rates[:,:18]=angles
    used=confidence>0.
    for i in range(len(angles)):
        for j in range(3):
            r=x[:,:,j][used].copy()
            r[:,11:13]=z[:,:,i][used]
            rates[i,18+j*18:36+j*18]=censored(r,y[:,:,j][used],confidence[used],
                                              low[:,:,j][used],high[:,:,j][used])
    return rates
