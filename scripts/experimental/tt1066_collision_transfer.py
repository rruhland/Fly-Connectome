"""Read the collision response from table tennis public observations alone."""
from pathlib import Path
import sys
import numpy as np
from . import tt1065_rotary_transfer as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1066_collision_transfer')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'table_tennis.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    source = Path('artifacts/tt905_confirmation/carry-02.json.gz')
    files = [source,A.MODEL,Path(A.__file__),Path(__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        source=str(source),method='Estimate normal restitution from the verified '
        '340 table tennis game using only camera trajectory before and after '
        'the strike and the TT1065 paddle frame estimated from encoders. '
        'Approximate the airborne interval by constant gravity. Estimate '
        'time of impact by the approaching ball reaching a radius and a '
        'half blade thickness away from the plane. Use the median bounded '
        'physical estimate. No paddle bouncing experience.'))


def sample(arm,w):
    if not w.get('outgoing'):
        return
    h = w['ticks']
    pose = arm.pose(np.array([v['q'] for v in h]))
    for i in range(2,len(h)):
        x = h[i-1]['x']
        if x is None or x[4]>=-.85:
            continue
        p,v = np.array(x).reshape(2,3)
        n = pose[i-1,3:]
        if v@n>0:
            n = -n
        a = (p-pose[i-1,:3])@n-.026
        b = (p+v/60-pose[i,:3])@n-.026
        if not a>=0>=b:
            continue
        tick = i-1+a/(a-b)
        t0 = (tick-i+1)/60
        t1 = (w['outgoing'][0][0]-w['t']-tick)/60
        if not .04<t1<.3:
            return
        g = np.array([0.,0.,-9.81])
        p0 = p+v*t0+.5*g*t0*t0
        out = (w['outgoing'][0][1][:3]-p0-.5*g*t1*t1)/t1
        u = (pose[i,:3]-pose[i-1,:3])*60
        approach = -(v+g*t0-u)@n
        separation = (out-u)@n
        if approach>1. and 0.<separation/approach<1.1:
            return [float(approach),float(separation)]


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    arm = A.Arm()
    rows = [v for pt in _read(Path(p['source']))['points'] for w in pt['windows']
            if (v:=sample(arm,w)) is not None]
    x,y = np.array(rows).T
    stats = dict(protocol=_hash(PLAN),n=len(rows),restitution=float(np.median(y/x)),
                 quantiles=np.percentile(y/x,[10,90]).tolist())
    print(stats)
    _write(MODEL,dict(**stats,observations=rows))


if __name__=='__main__':
    globals()[sys.argv[1]]()
