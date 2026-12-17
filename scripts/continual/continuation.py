"""CL418. Practice a continuation by observing the arm's response to paired attempts."""
import numpy as np

PROBE = np.repeat([.065,.016],5)
SCHEDULES = dict(gradual=(0,1,2),direct=(2,2,2))
N = 46


def motions(weights,ref,limits,row):
    stride,lo,hi = limits[:,:5]
    end = row['at']-row['first']
    path = np.asarray(row['reference'])
    ref = np.tile(ref[:5],(len(weights),1))
    output = []
    for t in range(N):
        j = min(len(path)-1,max(end-5,t+1))
        change = weights[:,:5]+np.clip(t+1-end,-6.,2.)*weights[:,5:]
        goal = path[j]+change
        u = np.clip((goal-ref)/stride,-.8,.8)
        ref = np.clip(ref+stride*u,lo,hi)
        output.append(u)
    return np.stack(output,axis=1)


def proposals(center):
    return center+np.vstack([np.zeros(10),np.diag(PROBE),-np.diag(PROBE)])


def features(q):
    return np.concatenate([q[...,1,:],4.*(q[...,1,:]-q[...,0,:])],axis=-1)


def update(center,measured,target):
    y = features(measured)
    if not np.isfinite(y[0]).all():
        return center.copy()
    x = (y[1:11]-y[11:21])/2.
    x[~np.isfinite(x).all(axis=1)] = 0.
    a = x@x.T+.018**2*np.eye(10)
    z = np.linalg.solve(a,x@(features(target)-y[0]))
    step = np.clip(z,-2.,2.)
    return np.clip(center+PROBE*step,-4.*PROBE,4.*PROBE)


def errors(q,target):
    x = np.linalg.norm(features(q)-features(target),axis=1)
    return np.where(np.isfinite(x),x,99.)


def select(rounds):
    # Neither stability nor contact labels are available when choosing.
    return min(((-int(won),error,i,j) for i,r in enumerate(rounds) if r['stage']==2
                for j,(won,error) in enumerate(zip(r['legal'],r['error'],strict=True))))[2:]
