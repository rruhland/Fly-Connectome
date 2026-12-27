"""CL1870. Condition a shared value model on the action just experienced."""
import numpy as np

ACTIONS = ("landing","join")
ROLES = ("online","frozen","wrong","ready","body","cold")


def features(ready, encoder, previous, ratio, clock, lateral):
    phase, period, _ = clock
    q = np.asarray(encoder)
    x = np.r_[np.asarray(ready).ravel()/np.sqrt(6.), q/2.,
              (q-previous)/.8,(ratio-.75)/.10,(period-9.)/1.5,phase/.18,lateral]
    if x.shape!=(16,) or not np.isfinite(x).all():
        raise ValueError("Expected complete public entry measurements")
    return x


def kernel(x, a, y, b):
    d = np.sum((x[:,None]-y[None,:])**2,axis=-1)
    return np.exp(-.5*d)*(1.+.5*(a[:,None]==b[None,:]))


class Memory:
    def __init__(self, practice, role="online"):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.width = {"ready":6,"body":12}.get(role,16)
        self.entries = [] if role=="cold" else list(practice)

    def predict(self, current):
        if not self.entries:
            return np.full(2,2.)
        keys, roles, counts = zip(*self.entries)
        x = np.array(keys)[:,:self.width]
        a = np.array(roles)
        q = np.array([current,current])[:,:self.width]
        cov = kernel(x,a,x,a)+.25*np.eye(len(x))
        cross = kernel(q,np.array(ACTIONS),x,a)
        return 2.+cross@np.linalg.solve(cov,np.array(counts)-2.)

    def step(self, current, feedback):
        if current is None:
            return "landing",None
        expected = self.predict(current)
        action = ACTIONS[int(expected[1]-expected[0]>.05)]
        if self.role!="frozen":
            heard = feedback(action)
            if heard is not None:
                label = ACTIONS[1-ACTIONS.index(action)] if self.role=="wrong" else action
                self.entries.append((current,label,heard))
        return action,expected
