"""CL410. Incremental contextual credit for an executed random motor direction."""
import numpy as np

WINDOW = 8
SHAPE = np.sin(np.pi*(np.arange(WINDOW)+.5)/WINDOW)
ROLES = ('zero','learn','reverse','broken','constant','one','half')


def key(query):
    f = np.asarray(query[:6])
    return np.r_[1.,np.clip((f-[0.,1.04,.44,0.,-3.3,.25])/[.3,.15,.16,1.,1.3,1.5],-1.,1.),query[-1]]


def perturb(base,correction,draw):
    # Reserve symmetric support around the deployed update, even near limits.
    u = base.copy()
    prefix = u[:2*WINDOW].reshape(2,WINDOW,5)
    mask = SHAPE[None,:,None]*np.minimum(.14,np.maximum(0.,.8-abs(prefix)))
    change = (.45*correction+.55*draw).reshape(2,1,5)
    prefix += mask*change
    fraction = mask.sum(axis=1)/(.14*SHAPE.sum())
    return u,fraction.ravel()


class Policy:
    def __init__(self,constant=False):
        self.count = 0
        self.size = 1 if constant else 8
        self.a = 12.*np.eye(self.size)
        self.b = np.zeros((self.size,10))

    def read(self,x):
        direction = np.linalg.solve(self.a,x[:self.size])@self.b
        return np.tanh(2.*direction)

    def write(self,x,draw,fraction,legal):
        v = x[:self.size]
        self.a += np.outer(v,v)
        self.b += np.outer(v,draw*fraction)*(1. if legal else -1.)
        self.count += 1


def draw(rng):
    return rng.choice([-1.,1.],size=10)


def train(rows):
    rng = np.random.default_rng(410)
    models = {k:Policy(k=='constant') for k in ROLES}
    for r in rows:
        x = key(r['query'])
        z,other = draw(rng),draw(rng)
        np.testing.assert_array_equal(z,r['draw'])
        np.testing.assert_array_equal(models['learn'].read(x),r['before'])
        for k,v in models.items():
            if k=='zero' or (k=='one' and r['i']>=1) or (k=='half' and r['i']>=12):
                continue
            v.write(x,other if k=='broken' else z,np.asarray(r['fraction']),r['legal']^(k=='reverse'))
    return models
