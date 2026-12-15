"""CL203. Predict each encoder change from the last observed change and references."""
import numpy as np

SCALE = .045


def features(prev,q,before,ref,goal,linear):
    velocity = (q-prev)/SCALE
    command = (goal-ref)/SCALE
    position = (ref-q)/SCALE
    last = (ref-before)/SCALE
    x = np.c_[np.ones(len(q)),q,velocity,command,position,last]
    if linear:
        return x
    # Multiple views of the tracking error approximate a loaded, saturating servo.
    end = position+command-velocity
    midpoint = (position+end)*.5
    block = np.c_[velocity,position,end,midpoint,midpoint-velocity*.5,
                  midpoint-last*.25,position-velocity*.5,(before-prev)/SCALE]
    smooth = np.tanh(block)
    saturated = np.tanh(2*block)
    local = np.c_[velocity,np.tanh(position),np.tanh(midpoint),np.tanh(end)]
    centered = q[:,1:4]+[1.4,1.35,-1.]
    coupling = (centered[:,:,None]*local[:,None,:]).reshape(len(q),-1)
    # Cross-joint dependence across shoulder, elbow and wrist.
    effort = np.tanh(midpoint)
    return np.c_[x,smooth,saturated,np.clip(block,-1.,1.),np.tanh(.4*block),
                 effort*abs(velocity),velocity*abs(effort),velocity*abs(velocity),
                 (last-command)*np.exp(-midpoint**2),coupling]


class Motion:
    def __init__(self,linear=False):
        self.linear = linear
        self.xx = self.xy = self.beta = None
        self.samples = 0

    def update(self,q,r):
        # Histories end when the shot ends. Never pad with invented states.
        prev,current,nxt,before,ref,goal = (a.reshape(-1,5) for a in
              (q[...,:-2,:],q[...,1:-1,:],q[...,2:,:],r[...,:-2,:],r[...,1:-1,:],r[...,2:,:]))
        valid = np.isfinite(np.c_[prev,current,nxt,before,ref,goal]).all(1)
        x = features(prev[valid],current[valid],before[valid],ref[valid],goal[valid],self.linear)
        y = (nxt[valid]-current[valid])/SCALE
        if self.xx is None:
            self.xx = .2*np.eye(x.shape[1])
            self.xy = np.zeros((x.shape[1],5))
        self.xx += x.T@x
        self.xy += x.T@y
        self.beta = None
        self.samples += len(y)

    def step(self,prev,q,before,ref,goal):
        if self.beta is None:
            self.beta = np.linalg.solve(self.xx,self.xy)
        x = features(prev,q,before,ref,goal,self.linear)
        return q+np.clip(SCALE*(x@self.beta),-.08,.08)


def rollout(model,prev,q,reference):
    history = []
    for j in range(1,reference.shape[1]-1):
        goal = reference[:,j+1]
        if model is None:
            step = q+np.clip(goal-q,-SCALE,SCALE)
        else:
            step = model.step(prev,q,reference[:,j-1],reference[:,j],goal)
        history.append(step)
        prev,q = q,step
    return np.stack(history,axis=1)
