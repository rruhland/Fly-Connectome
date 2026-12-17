"""CL421. Learn contrasts in legal reward within an input, between movements."""
import numpy as np

ROLES = ('quadratic','linear','constant','shuffled')


def center(a):
    return a-a.mean(axis=1,keepdims=True)


def fit(a,b):
    x = a.reshape(-1,a.shape[-1])
    y = b.reshape(len(x),-1)
    return np.linalg.solve(x.T@x+.03*len(x)*np.eye(x.shape[1]),x.T@y)


def design(x,z,role):
    if role=='constant':
        x = x[:,:1]
    linear = (x[:,None,:,None]*z[:,:,None,:]).reshape(*z.shape[:2],-1)
    if role=='linear':
        return linear
    # Full matrix uses both off-diagonals and yields symmetric coefficients.
    squares = (z[:,:,:,None]*z[:,:,None,:]).reshape(*z.shape[:2],-1)
    return np.concatenate((linear,-squares),axis=-1)


class Model:
    def __init__(self,f,motion,rates,awards):
        self.mean = f.mean(0)
        self.scale = np.maximum(f.std(0),1.e-4)
        a = motion.reshape(-1,motion.shape[-1])
        _,s,v = np.linalg.svd(a,full_matrices=False)
        self.basis = v[:3].T*np.sqrt(len(a))/s[:3]
        z = motion@self.basis
        self.decode = fit(z,rates)
        x = self.context(f)
        rng = np.random.default_rng(421)
        broken = np.stack([rng.permutation(r) for r in awards])
        self.weights = {k:fit(center(design(x,z,k)),center(broken if k=='shuffled' else awards))
                        for k in ROLES}

    def context(self,f):
        return np.column_stack((np.ones(len(f)),(f-self.mean)/self.scale))

    def predict(self,f,z,k):
        return (design(self.context(f),z,k)@self.weights[k])[...,0]


def comparisons(y,score):
    mask = y[:,:,None]>y[:,None,:]
    diff = score[:,:,None]-score[:,None,:]
    points = ((diff>1.e-10)+.5*(abs(diff)<=1.e-10))*mask
    count = mask.sum((1,2))
    use = count>0
    return use,points.sum((1,2))[use]/count[use]


def evaluate(train,test):
    model = Model(*train)
    f,motion,rates,y = test
    z = motion@model.basis
    du = z@model.decode-rates
    fraction = float(1.-np.sum(du**2)/np.sum(rates**2))
    scores = {}
    for k in ROLES:
        use,result = comparisons(y,model.predict(f,z,k))
        scores[k] = dict(mean=float(result.mean()),credit=result.tolist())
    return dict(reconstruction=fraction,mixed=np.flatnonzero(use).tolist(),scores=scores)
