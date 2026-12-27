"""CL1650. Preserve the original absolute destination and its four-tick revision."""
import numpy as np

from . import award_pan as pan
from .intercept_memory import address, decode


def prepare(d,limits,wait):
    if wait<1:
        raise ValueError('No waiting interval')
    length = min(pan.WIDTH,wait)
    u = np.zeros((wait,5))
    u[:length] = pan.pulse(d,limits)[:length]
    return u


def finish(bank,f,initial,current,limits,revision):
    def terminal(x):
        ids,w = address(bank[0],x)
        code = w@bank[1][ids]
        code[:5] += initial-current
        return decode(code,60*x[2],current,limits)
    u = terminal(f)
    if revision['length']<=4 and revision['changed']:
        # The later optical packet can revise only the fifth and later writes.
        v = terminal(f+revision['gain']*(revision['weight']*np.array(revision['delta'])))
        v[4:8] += (v[:4]-u[:4]).mean(0)
        v[:4] = u[:4]
        u = np.clip(v,-.8,.8)
    return np.pad(u,((0,pan.meeting.HORIZON-len(u)),(0,0)))


def commands(bank,p,r,award,d,limits):
    cue = r['tick']
    before = prepare(d,limits,cue-award)
    initial = np.array(p['obs'][award][3])
    np.testing.assert_array_equal(initial,p['obs'][cue][3])
    now = initial+before.sum(0)*limits[0]
    assert np.all((limits[1]-1.e-10<=now)&(now<=limits[2]+1.e-10))
    return before,now,finish(bank,np.array(r['choice']['f']),initial,now,limits,r['revision'])
