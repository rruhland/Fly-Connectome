"""CL751. Independent first starts testing the long tail of CL750."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_control as study, complete_offer

ROOT=Path('artifacts/cl751_shaft_repeat')


def conditions(n):
    return dict(study.conditions(n),seed=75101+n,sign=study.prior.SIGNS[n//8])


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=study.play.desk.residual.fit(study.play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with patch.object(study.long_offer,'LAST',complete_offer.LAST),study.play.engine('shaft_control') as engine:
        for n in range(i,24,4):
            key=conditions(n)
            for role in study.ROLES:
                row=study.offer(key,role,model,engine)
                data.append(row)
                print(key['seed'],role,row['end'],len(row['contacts']),flush=True)
    study.play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
