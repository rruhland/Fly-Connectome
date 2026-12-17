"""CL404. Read rates from demonstrations retrieved by a single public query."""
import numpy as np

ROLES = ('teacher','affine','nearest','soft','unaligned','small','broken')
SCALE = np.array([.09,.07,.14,1.,1.,1.,1.5])


def align(u,duration,query):
    # Interpolate the accumulated command so changing speed preserves its integral.
    n,t,d = u.shape
    x = np.minimum(t,duration[:,None]/query*np.arange(t+1))
    i = x.astype(int)
    a = (x-i)[:,:,None]
    lut = np.concatenate((np.zeros((n,1,d)),np.cumsum(u,axis=1)),axis=1)
    j = np.arange(n)[:,None]
    return np.diff((1.-a)*lut[j,i]+a*lut[j,np.minimum(i+1,t)],axis=1)


def recall(keys,values,query,role):
    dx = (keys-query)/SCALE
    cost = np.sum(dx*dx,axis=1)
    idx = np.argsort(cost,kind='stable')[:32]
    if role=='nearest':
        return values[idx[0]].copy()
    d = dx[idx]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    if role!='soft':
        # Local linear fit evaluated at the query, via signed attention weights.
        basis = np.column_stack([np.ones(len(idx)),d])
        gram = basis.T@(w[:,None]*basis)+np.diag([0.]+[.08]*d.shape[1])
        w *= basis@np.linalg.solve(gram,np.eye(len(gram))[0])
    w /= w.sum()
    u = values[idx] if role!='broken' else values[(idx+len(values)//2)%len(values)]
    if role!='unaligned':
        u = align(u,keys[idx,2],query[2])
    return np.clip(np.einsum('i,ijk->jk',w,u),-.8,.8)
