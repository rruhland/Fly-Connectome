"""CL380. Compare equivalent lateral objectives using one acquired motor."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import swing_room as center
from .swing_room import job,actor,forecast,digest,_read,_write

ROOT = Path('artifacts/cl380_aim_freedom')
GRID = (-.48,-.32,-.16,0.,.16,.32,.48)
ROLES = ('base','center',*map(str,GRID),'drift')


def drift(x,v):
    return float(np.clip(x[0]+.65*v[0],-.48,.48))


def requests(player,arm,shift,h,r):
    _,f,q,v,t = forecast.request(player,arm,h,r)
    x,vin = forecast.at_clock(f,t)
    def one(side):
        _,_,pose,rate,clock = forecast.request(player,arm,h,dict(r,sign=side))
        assert clock==t
        delta = center.change(arm,shift,f,pose,rate,t,player.limits,side)[-1]
        return pose+delta[:5],rate,t+delta[5]
    return [(q,v,t),one(r['sign'])]+[one(k/.32) for k in (*GRID,drift(x,vin))]


def commands(player,h,goals):
    return np.stack([actor.movement(player,q,v,t,h['ref']) for q,v,t in goals])


def run(slot):
    def save(path,d):
        for f in (Path(__file__),Path(job.__file__),Path(center.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
