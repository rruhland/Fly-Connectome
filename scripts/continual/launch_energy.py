"""CL775. Artificial vertical impulses, confined to the diagnostic world."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import reference_motion as old

ROOT=Path('artifacts/cl775_launch_energy')
SCRIPT=old.study.SCRIPT
play=old.study.play
motor=old.study.motor
ROLES=('low','second','later','both')


def conditions(n,flex):
    return dict(old.conditions(n,flex),seed=77501+n)


def plans(part):
    for n in (part,part+4):
        for flex in (False,True):
            for arm in ROLES:
                yield conditions(n,flex),arm


def changed(arm,k):
    return k>=2 and (arm=='both' or (arm=='second' and k==2) or (arm=='later' and k>2))


def law(arm):
    assert arm in ROLES
    class Vertical(play.desk.World):
        def move(self,dt,gravity,previous,current,t):
            before=len(self.hits)
            if before==1:
                self.elasticity=.70
            incoming=self.velocity[2]-(9.81*play.desk.INTERVAL/20 if gravity else 0.)
            super().move(dt,gravity,previous,current,t)
            if len(self.hits)>before and changed(arm,before+1):
                self.velocity[2]+=(.84-.70)/1.70*(self.velocity[2]-incoming)
                self.hits[-1]['outgoing']=self.velocity.tolist()
    return Vertical


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(motor.long_offer,'LAST',59),play.engine(SCRIPT) as engine:
        for key,arm in plans(i):
            with patch.object(play.desk,'World',law(arm)):
                r=motor.offer(key,'gradual',model,engine)
            rows.append(dict(r,arm=arm))
            print(key['seed'],key['flex'],arm,len(r['contacts']),flush=True)
    play.save(ROOT/f'part-{i}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
