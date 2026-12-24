"""CL762. Change contact law in the environment after the passive first rebound."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import common_lift as study

ROOT=Path('artifacts/cl762_rebound_switch')
panel=study.old.panel
play=panel.motor.play
LEVELS=(.70,.84)


def law(value):
    class Changed(play.desk.World):
        def move(self,dt,gravity,previous,current,t):
            if len(self.hits)==1:
                self.elasticity=value
            super().move(dt,gravity,previous,current,t)
    return Changed


def cases(i):
    for n in range(i,study.N,4):
        for flex in (False,True):
            for level in LEVELS:
                yield study.conditions(n,flex),level


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(panel.motor.long_offer,'LAST',study.LAST),play.engine(study.SCRIPT) as engine:
        for key,level in cases(i):
            with patch.object(play.desk,'World',law(level)):
                r=panel.motor.offer(key,'gradual',model,engine)
            rows.append(dict(r,level=level))
            print(key['seed'],key['flex'],level,len(r['contacts']),flush=True)
    play.save(ROOT/f'part-{i}.json.gz',rows)
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
