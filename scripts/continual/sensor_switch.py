"""CL767. Independently intervene on exposure and impact physics in the renderer."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import rebound_switch as change

ROOT=Path('artifacts/cl767_sensor_switch')
SCRIPT=change.study.SCRIPT
LAST=59
AGES=(40,60)
SHUTTERS=(31,46)
LEVELS=change.LEVELS
play=change.play
motor=change.panel.motor
optics=play.desk.optics


def plans(part):
    for n in (part,part+4):
        key=dict(change.study.conditions(n,bool(n%2)),mode='roll',seed=76701+n)
        for a,s,v in product(AGES,SHUTTERS,LEVELS):
            yield key,dict(initial=AGES[n//4],age=a,shutter=s,level=v)


def sensor_at(sensor,stamp,hits,initial,age,shutter,level):
    if len(hits)>1 and stamp>hits[1]['time']:
        return replace(sensor,age=age/1000,shutter=shutter/1000)
    return replace(sensor,age=initial/1000,shutter=.031)


def camera(params):
    class Switched(optics.Stream):
        def image(self,stamp,sample):
            # Only the renderer has the world. Receipt times remain unchanged.
            self.sensor=sensor_at(self.sensor,stamp,sample.__self__.hits,**params)
            return super().image(stamp,sample)
    return Switched


def offer(key,params,model,engine,role='gradual'):
    with patch.object(play.desk,'World',change.law(params['level'])), \
            patch.object(optics,'Stream',camera(params)),patch.object(motor.long_offer,'LAST',LAST):
        r=motor.offer(key,role,model,engine)
    return dict(r,**params)


def run(part):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    rows=[]
    with play.engine(SCRIPT) as engine:
        for key,params in plans(part):
            r=offer(key,params,model,engine)
            rows.append(r)
            print(r['seed'],r['age'],r['shutter'],r['level'],len(r['contacts']),flush=True)
    play.save(ROOT/f'part-{part}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
