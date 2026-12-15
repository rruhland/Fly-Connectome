"""CL194. Learn a persistent action correction per unit image change from public scores."""
import numpy as np

GAIN = np.arange(-3,4)
MOVES = np.array([0,-1,1,-2,2,-3,3])
MODES = ('full','uniform','none','reset','wins','faults','binary','last','random','blind','simple','calibrated')


def fit(x,y):
    from . import relative_action as rel
    ids = rel.group(x[:,0])
    # Cluster rank only. Neither archival slot nor its wrist-action labels are used.
    med = np.vstack([np.median(z[ids==i],axis=0) for z in (x,y) for i in range(3)])
    design = np.column_stack([np.ones(6),np.tile([-1,0,1],2),np.repeat([-1,1],3)])
    beta = np.linalg.lstsq(design,med,rcond=None)[0]
    transform = beta[1:]@rel.p.metric(np.vstack([x,y]))
    return beta[0],np.linalg.solve(transform@beta[1:].T,transform)[0]


def read(axis,features):
    z = (features-axis[0])@axis[1]
    return np.where(np.isfinite(z),z,0.)


def corrections(image):
    return np.rint(image*GAIN).clip(-3,3).astype(int)+3


def decide(mode,prob,legal,signed,image,goal,calibrated=None):
    values = 1.5*legal+.5*goal*signed
    if mode=='none':
        score = values[:,:,3]
    elif mode=='calibrated':
        score = values[:,:,calibrated+3]
    elif mode=='blind':
        score = np.einsum('naj,nj->na',values,prob)
    else:
        score = np.einsum('naj,nj->na',values[:,:,corrections(image)],prob)
    return np.argmax(score,axis=1)


def update(mode,prob,legal,signed,image,goal,action,paid,target):
    if mode in ('none','uniform','calibrated'):
        return prob
    rows = np.arange(len(action))
    if mode=='simple':
        estimate = np.sign((MOVES[action]+np.where(target,goal,-goal))*image)
        write = paid&(estimate!=0)
        return np.where(write[:,None],np.eye(7)[3+2*estimate.astype(int)],prob)
    steps = np.arange(7) if mode=='blind' else corrections(image)
    p = legal[rows,action][:,steps]
    q = signed[rows,action][:,steps]
    success = p if mode=='binary' else .5*(p+np.where(target[:,None],goal,-goal)*q)
    evidence = np.where(paid[:,None],success,1.-p)
    if mode in ('wins','faults'):
        evidence[paid!=(mode=='wins')] = 1.
    posterior = evidence if mode=='last' else prob*evidence
    result = posterior/posterior.sum(axis=1,keepdims=True)
    return .95*result+.05/7 if mode=='blind' else result
