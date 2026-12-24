"""CL755. Paired motion from raw simulated views. No hidden condition in the actor."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_control as motor

ROOT=Path('artifacts/cl755_lift_interval')
ROLES=('center','drift','mid','interval')
N=8
LAST=60
SCRIPT='lift_interval'


def conditions(n,flex):
    return dict(seed=75501+n,mode='slow' if n%2 else 'roll',flex=flex,sign=(0,1,-1)[n%3],swap=bool((n//2)%2))


def plans(i,study):
    for n in range(i,study.N,4):
        for flex in (False,True):
            for role in study.ROLES:
                yield study.conditions(n,flex),role


def run(i,study):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=motor.play.desk.residual.fit(motor.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(motor.long_offer,'LAST',study.LAST),motor.play.engine(study.SCRIPT) as engine:
        for key,role in plans(i,study):
            row=motor.offer(key,role,model,engine)
            rows.append(row)
            print(key['seed'],key['flex'],role,row['end'],len(row['contacts']),flush=True)
    motor.play.save(study.ROOT/f'part-{i}.json.gz',rows)
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.modules[__name__])
