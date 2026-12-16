"""Shared steering objective expressed by a requested impulse direction."""
import numpy as np

ROLES = ('all','first','wins','faults','none','sign','reverse','hold')


class Alignment:
    def __init__(self):
        self.total = np.zeros(2)
        self.count = 0

    def observe(self,arm,q,incoming,departure):
        if not np.isfinite(np.r_[q,incoming,departure]).all():
            return
        normal = arm.pose(q)[0,3:]
        roll = arm.tangent(q)[3:,4]
        jump = departure-incoming
        # A paddle can present either face. Estimate the orientation modulo pi.
        phase = 2*np.arctan2(jump@roll,jump@normal)
        self.total += [np.cos(phase),np.sin(phase)]
        self.count += 1

    def angle(self):
        return float(.5*np.arctan2(self.total[1],self.total[0]))


def practice(arm,records):
    groups = {k:Alignment() for k in ('all','first','wins','faults')}
    for q,v,y,legal in records:
        for key in ('all','wins' if legal else 'faults','first'):
            model = groups[key]
            if key!='first' or model.count==0:
                model.observe(arm,q,v,y)
    angles = {k:a.angle() for k,a in groups.items()}
    angles.update(none=0.,sign=float(.12*np.sign(angles['all'])),reverse=-angles['all'],hold=None)
    return angles,{k:a.count for k,a in groups.items()}


def command(arm,q,ref,stride,direction,estimate):
    if estimate is None:
        return np.zeros(5)
    effective = q.copy()
    effective[4] += estimate
    normal = arm.pose(effective)[0,3:]
    tangent = arm.tangent(effective)[3:]
    desired = direction if normal@direction>=0 else -direction
    correction = tangent.T@np.linalg.solve(tangent@tangent.T+.01*np.eye(3),desired-normal)
    return np.clip((q+correction-ref)/stride,-.8,.8)
