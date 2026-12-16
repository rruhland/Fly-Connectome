"""CL347. Free the approach to a moving contact using posture and time together."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import local_effects as job
from .local_effects import actor,forecast,digest,_read,_write

ROOT = Path('artifacts/cl347_swing_room')
ROLES = ('base','room','fixed','reverse','raw','center')


def deficit(q,u,limits):
    lo,hi = limits[1:,:5]
    required_min = lo+np.maximum(0.,3*u)
    required_max = hi+np.minimum(0.,3*u)
    return np.clip(q,required_min,required_max)-q


def direction(f,t,side):
    x,v = forecast.at_clock(f,t)
    jump = actor.flight.goal(x,side,'gravity')-v
    return jump/np.linalg.norm(jump)


def change(arm,shift,f,q,v,t,limits,side):
    raw = deficit(q,v,limits)
    if not np.any(raw):
        return np.zeros((len(ROLES),6))
    pos = arm.pose(q)[0]
    sign = np.sign(pos[4])
    n = sign*pos[3:]
    jac = arm.tangent(q)
    x,velocity = forecast.at_clock(f,t)
    # A later contact target moves along the ball path and aims at a new normal.
    space = np.column_stack((jac[:3],-velocity/60.))
    normal = sign*jac[3:]
    wish = (direction(f,t+.1,side)-direction(f,t-.1,side))/.2
    turn = np.column_stack((normal,-wish))
    axial = n@space-np.r_[(x-pos[:3]-shift)@normal,0.]
    bounds = np.eye(6)[:5][raw!=0]
    def solve(fixed=False,center=False):
        design = np.vstack([bounds/.018,space/(.006 if center else .035),
                            turn/(.09 if center else .020),axial/.004,np.diag([6.]*5+[.5])])
        count = 5 if fixed else 6
        target = np.r_[raw[raw!=0]/.018,np.zeros(13)]
        step = np.linalg.lstsq(design[:,:count],target,rcond=None)[0]
        if fixed:
            step = np.r_[step,0.]
        return step/max(1.,abs(step[5])/3.,np.max(abs(step[:5]))/.24)
    room = solve()
    blind = np.r_[raw*np.linalg.norm(room[:5])/np.linalg.norm(raw),0.]
    return np.stack([np.zeros(6),room,solve(fixed=True),-room,blind,solve(center=True)])


def requests(player,arm,shift,h,r):
    _,f,q,v,t = forecast.request(player,arm,h,r)
    return q,v,t,change(arm,shift,f,q,v,t,player.limits,r['sign'])


def commands(player,h,g):
    q,v,t,deltas = g
    return np.stack([actor.movement(player,q+d[:5],v,t+d[5],h['ref']) for d in deltas])


def run(slot):
    def save(path,d):
        for f in (Path(__file__),job.source.ROOT/'PROTOCOL.md'):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
