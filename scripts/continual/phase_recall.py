"""CL734. Time calibration memory across process restarts."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import drift_views as study
from .drift_views_score import measurements
from .exposure_play import engine, trial, desk, save
from .identity_gap import Identity

ROOT=Path('artifacts/cl734_phase_recall')
ROLES=('lead','fixed','phase','global','cross')


def empty():
    return {k:[dict(sum=0.,n=0) for _ in range(3)] for k in ROLES}


def mode(index,slot):
    return 'slow' if (slot in (1,2))!=bool(index%2) else 'roll'


@contextmanager
def exchange(memory,swap):
    with engine('phase_recall') as call:
        def step(role,sample):
            return call(dict(role=role,memory=memory,swap=swap) if role else None,sample)
        def finish(row):
            point=measurements(row).get('tilt')
            return call('save',point['value'] if point else None)
        yield step,finish


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model=desk.residual.fit(desk.residual.pairs()[:4],False)
    start=process_time()
    data=[]
    swap=index>=2
    memory=empty()
    with patch.object(study.play,'rig_for',study.rig_for):
        for slot in range(4):
            seed=73401+index*4+slot
            for role in ROLES:
                with exchange(memory[role],swap) as (step,finish):
                    row=trial(seed,role,mode(index,slot),True,model,step,gate_type=Identity,
                              frequency=1.27 if swap else 1.)
                    record=finish(row)
                    data.append(dict(row,swap=swap,prior=memory[role],record=record))
                    memory[role]=record['memory']
                    print(seed,role,[round(h['speed']*1000) for h in row['contacts'][:3]],flush=True)
    save(ROOT/f'part-{index}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
