"""CL305. Compare final feedback and assistance from a practiced movement."""
import numpy as np

GOALS = ('constant','gravity','learned')
ROLES = tuple(f'{time}_{goal}' for time in ('terminal','early','late') for goal in GOALS)+(
    'early_twist','late_twist','original')
OPTIONS = tuple((role,s) for role in ROLES for s in (-1,1))


def unit(v):
    return v/np.linalg.norm(v)


def pursue(path,initial,limits,prior,start):
    """Replace only future references. Catch up under the same slew limit."""
    stride,lo,hi = limits[:,:5]
    reference = initial.copy()
    current = initial.copy()
    result = []
    for i,u in enumerate(path):
        reference = np.clip(reference+u*stride,lo,hi)
        if i<start:
            rate = prior[i]
        else:
            rate = np.clip((reference-current)/stride,-.8,.8)
        result.append(rate)
        current = np.clip(current+rate*stride,lo,hi)
    return np.array(result)


def assist(arm,bank,j,pose,tick,initial,desired,offset,path):
    goal = pose.copy()
    if desired is not None:
        normal = arm.pose(pose)[0,3:]
        normal *= np.sign(normal[1])
        change = desired-normal*(normal@desired)
        delta = bank['readout'][j,:,3:]@change
        goal += np.clip(delta[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
    goal[4] -= offset
    return path.motion(goal,bank['rate'][j],tick,initial,bank['limits'],46)


def alternatives(arm,player,h,offset,targets,source):
    from . import pose_recall as path,arrival_clock as cam
    orig,start,vin = source
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    f = player.observer.predict(*cam.features(h['x']))
    bank = player.params
    j,pose,tick = path.retrieve(bank,f,initial,'metric')
    rates,goals = [],[]
    for k,s in OPTIONS:
        moves = orig.copy()
        desired = None
        if k!='original':
            time,mode = k.split('_')
            if mode!='twist':
                desired = unit(targets[s][mode]-vin)
            if time=='terminal':
                moves[start:] = 0
            else:
                moves = assist(arm,bank,j,pose,tick,initial[5:],desired,offset,path)
                if time=='late':
                    moves = pursue(moves,initial[5:],player.limits,orig,start)
        rates.append(moves)
        goals.append(desired)
    return np.array(rates),goals
