"""CL741. Render the three changed controllers on CL739 releases."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import joint_moments as old, exposure_play as play

ROOT=Path('artifacts/cl741_action_memory')
ROLES=('online','zero','frozen')


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    with patch.object(play,'rig_for',old.old.rig_for),play.engine('action_memory') as engine:
        for n in range(i,8,4):
            mode,swap,sign=old.conditions(n)
            for flex in (False,True):
                for role in ROLES:
                    row=old.offer(73901+n,role,mode,flex,swap,sign,model,engine)
                    data.append(row)
                    print(73901+n,flex,role,[round(h['speed']*1000) for h in row['contacts'][:4]],flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
