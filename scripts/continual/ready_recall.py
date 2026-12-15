"""CL289. Retrieve a follow-up action from the first inward camera estimate."""
import numpy as np
from . import shared_stroke as stroke

SCALE = np.array([.20,.30,.10,.5,1.5,1.])


def choose(bank,packet,ordinary=False):
    def distance(item):
        return np.linalg.norm((item['packet']-packet)/SCALE)
    return min((v for v in bank if not ordinary or 'pose' not in v),key=distance)


def tape(pose,ref,limits,lead,onset):
    u = stroke.prepare(pose,ref,limits,lead)
    current = ref[:5].copy()
    for cmd in u:
        current = np.clip(current+cmd*limits[0,:5],*limits[1:,:5])
    v,_ = stroke.motion(pose,onset,current,limits)
    return np.concatenate((u,v))
