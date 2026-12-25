"""CL1000. Fixed-horizon movement and settling from matched physical histories."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import session_play as play, continuous_ready_score as prior
from .continuous_ready_score import score,paired,load,STEP

ROOT = Path('artifacts/cl1000_return_profile')
NAMES = ('original','ramp','split','average')
SCRIPT = 'return_profile'


def commands(name,old,goal):
    start = np.array(old)/STEP
    delta = np.array(goal)/STEP-start
    n = max(1,int(np.ceil(max(abs(delta))/2)))
    ramp = np.minimum(np.arange(1,31),n)
    taps = dict(ramp=[1.],split=[.5,0,0,.5],average=[.25]*4)[name]
    progress = np.convolve(ramp,taps)[:30]
    return STEP*np.floor(start+np.outer(progress,delta)/n+.5)


def measure(world,old,goal,tail,name):
    u = np.array([old]+[t['issued'] for t in tail[:-1]])
    assert max(abs(u).flat)<=3 and max(abs(np.diff(u,axis=0)).flat)<=2*STEP
    assert np.all(u[30:]==goal)
    if name!='original':
        np.testing.assert_array_equal(u[1:31],commands(name,old,goal))
    last = int(max(np.flatnonzero(np.any(np.diff(u,axis=0),axis=1)),default=-1))+1
    start = len(world.frames)-1
    for i,t in enumerate(tail[:-1],-45):
        world.advance(i,t['steps'])
    clock = np.array(world.times[start:])
    centers = np.array([world.rig.face(world.sample(t)) for t in clock])
    distance = np.linalg.norm(np.diff(centers,axis=0),axis=1)
    speed = distance/np.diff(clock)
    windows = []
    for j in range(last,31):
        a,b = 22*j,22*(j+3)
        assert abs(clock[b]-clock[a]-.1)<1.e-10
        windows.append((float(1000*distance[a:b].sum()),float(max(speed[a:b]))))
    fails = [i for i,(p,v) in enumerate(windows,last) if p>1. or v>.05]
    settle = max(fails,default=last-1)+1
    def motion(q):
        return paired.motion.score(np.arange(46)/30,q,paired.motion.AXES)
    return dict(last=last,path=windows[-1][0],speed=windows[-1][1],flag=30 in fails,
                settled=settle if settle<=30 else None,residual=float(1000*distance[22*last:].sum()),
                issued=motion(u),measured=motion([t['measured'] for t in tail]))


def gather(g):
    start = process_time()
    rows = (r for r in play.sim.play.read(play.path(g)) if r['role']=='filter')
    past,out = [],[]
    with play.sim.play.engine(SCRIPT) as engine:
        for r,item in zip(rows,play.offers(g),strict=True):
            (key,level,angle,j),place,wrist,offset = item
            assert r['seed']==key['seed']
            past += [t['issued'] for t in r['warm']+r['idle']]
            goal = r['prefix']['origin']
            baseline = [t['issued'] for t in r['prefix']['prep']]
            cases = {}
            with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
                rig = play.sim.motor.prior.rig_for(key['mode'],key['flex'])[0]
                world = play.sim.play.desk.World(rig,key['seed'],'drop')
                world.kind = 'empty'
                world.times[0] = (-45-len(past))/30
                for name in NAMES:
                    answer = engine(dict(name=name,past=past,baseline=baseline,target=goal,count=len(past),
                                         sign=key['sign'],mechanics=play.job.run.alternate(g)),None)
                    tail = answer['tail']
                    if name=='original':
                        for i,t in enumerate(answer['before'],-45-len(past)):
                            world.advance(i,t['steps'])
                        for t,b in zip(tail,r['prefix']['prep']+r['trace'][:16],strict=True):
                            assert t['measured']==b['measured']
                    trial = copy(world)
                    trial.frames,trial.times,trial.flex = world.frames[-1:],world.times[-1:],copy(world.flex)
                    cases[name] = measure(trial,past[-1],goal,tail,name)
            out.append(dict(seed=key['seed'],flex=key['flex'],cases=cases))
            past += baseline+[t['issued'] for t in r['trace']]
    return out,process_time()-start


def grade(data):
    def summary(name):
        cases = [r['cases'][name] for r in data]
        def motion(field):
            def axis(k):
                v = [c[field][k] for c in cases if c[field][k]['speed'] is not None]
                return dict(n=len(v),turns=sum(m['reversals'] for m in v),
                            jerk=median(m['jerk_per_speed'] for m in v) if v else None,
                            speed=median(m['speed'] for m in v) if v else None)
            return {k:axis(k) for k in paired.AXES}
        return dict(flags=[r['seed'] for r in data if r['cases'][name]['flag']],
                    path=max(c['path'] for c in cases),peak=max(c['speed'] for c in cases),
                    residual=median(c['residual'] for c in cases),
                    settled=median(31 if c['settled'] is None else c['settled'] for c in cases),
                    issued=motion('issued'),measured=motion('measured'))
    scores = {k:summary(k) for k in NAMES}
    checks = {}
    old = scores['original']
    for k in NAMES[1:]:
        v = scores[k]
        a,b = (x['measured']['arm'] for x in (v,old))
        checks[k] = dict(violations=len(v['flags'])<=len(old['flags']),path=v['path']<old['path'],
                         settled=v['settled']<=old['settled'],jerk=a['jerk']<=.9*b['jerk'],
                         speed=a['speed']>=.85*b['speed'],turns=a['turns']<=b['turns'])
    a,b = scores['split'],scores['average']
    credit = a['path']<b['path'] and a['measured']['arm']['jerk']<b['measured']['arm']['jerk']
    return dict(scores=scores,checks=checks,credit=credit)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(__file__).with_suffix('.cjs'),Path(paired.motion.__file__),
             score.audit.PLANT,Path(play.__file__),Path(play.sim.play.desk.__file__)}
    old = load(play.ROOT/'results.json',files)
    baseline = {r['seed']:r['recovery']['blade'] for r in old['groups']['filter']+old['waits']['filter']}
    with ProcessPoolExecutor(4) as pool:
        rows,cpu = zip(*pool.map(gather,range(4)))
    data = sum(rows,[])
    assert len(data)==len(baseline)==28
    for r in data:
        for k in ('path','speed'):
            assert abs(r['cases']['original'][k]-baseline[r['seed']][k])<1e-7
    result = grade(data)
    result.update(data=data,cpu=sum(cpu)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['credit'],result['cpu'])
    for k,v in result['scores'].items():
        print(k,v['flags'],v['path'],v['settled'],v['measured']['arm'])


if __name__=='__main__':
    main()
