"""CL506. First contact footprint of the stationary simulated fixture."""
from contextlib import closing
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch
import numpy as np
from . import scatter

ROOT = Path('artifacts/cl506_release_clearance')


def grid():
    for i in range(-6,7):
        for j in range(-6,7):
            if i*i+j*j<=36:
                for speed in (0,64):
                    yield 8*i,8*j,speed


def release(x,y,speed):
    r = np.hypot(x,y) or 1.
    return (x/1000,y/1000,.26),(speed*x/(1000*r),speed*y/(1000*r),0.)


def simulate(world,seed,x,y,speed):
    from scripts.experimental.tt1060_bounce_world import CENTER
    offset,velocity = release(x,y,speed)
    def start():
        world.arena.ball[:] = CENTER+offset
        world.arena.velocity[:] = velocity
    with patch.object(world.arena,'_opening',start):
        world.reset(seed)
    for _ in range(30):
        stop = world.step(np.zeros(6))
        if stop or len(world.arena.events)>1:
            break
    events = world.arena.events
    result = 'none'
    if len(events)>1:
        hit = events[1]
        result = 'blade' if hit['kind']=='contact' else hit.get('collider',hit.get('reason'))
        if world.reason=='rim_or_underside':
            result = 'rim'
    return dict(x=x,y=y,speed=speed,hit=result,time=events[-1]['time']),events


def run():
    from scripts.experimental import tt1061_wrist_bounce as wrist,tt1064_clear_grasp as neck,tt1060_bounce_world as physics
    from . import achieved_drop as base
    from collections import Counter
    start = process_time()
    rows = []
    paths = {Path(m.__file__) for m in (wrist,neck,physics,scatter,scatter.study,base)}
    paths.update([ROOT/'PROTOCOL.md',Path(__file__)])
    for k in range(2):
        params = scatter.condition(4*k)[1][0]
        seed = 32818000+k
        with neck.longer_neck():
            world = wrist.WristWorld(physics=params)
        with closing(world):
            for x,y,speed in grid():
                record,events = simulate(world,seed,x,y,speed)
                rows.append(dict(record,rig=k))
                if speed and x*x+y*y==32**2 and x*y==0:
                    i = [(32,0),(-32,0),(0,32),(0,-32)].index((x,y))
                    path = scatter.ROOT/f'hold-{4*k+i}.json.gz'
                    paths.add(path)
                    saved = base._read(path)['record']['tape']['events']
                    assert json.loads(json.dumps(events))==saved[:len(events)],(record,events,saved[:len(events)])
    summary = []
    for k in range(2):
        for speed in (0,64):
            panel = [r for r in rows if r['rig']==k and r['speed']==speed]
            for bound in (16,24,32,40,48):
                counts = dict(Counter(r['hit'] for r in panel if r['x']**2+r['y']**2<=bound**2))
                print(k,speed,bound,counts)
                summary.append(dict(rig=k,speed=speed,radius=bound,counts=counts))
            print([(r['y'],r['hit']) for r in panel if not r['x']])
    result = dict(summary=summary,rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in paths})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    run()
