"""CL753. Repeated non-overlapping stress at holds and reversals, matched by release."""
from contextlib import ExitStack
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_repeat as previous

ROOT=Path('artifacts/cl753_repeat_settling')
motor=previous.study
LAST=previous.complete_offer.LAST


def plans(i):
    for n in range(i,24,4):
        base=previous.conditions(n)
        yield dict(base,flex=not base['flex']),'single'
        if base['sign']:
            for flex in (False,True):
                yield dict(base,flex=flex),'repeat'


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=motor.play.desk.residual.fit(motor.play.desk.residual.pairs()[:4],False)
    rows=[]
    with ExitStack() as stack:
        stack.enter_context(patch.object(motor.long_offer,'LAST',LAST))
        engines={k:stack.enter_context(motor.play.engine(name)) for k,name in
                 [('single','shaft_control'),('repeat','repeat_settling')]}
        for key,kind in plans(i):
            row=motor.offer(key,'center',model,engines[kind])
            rows.append(dict(row,kind=kind))
            print(key['seed'],key['flex'],kind,row['end'],len(row['contacts']),flush=True)
    motor.play.save(ROOT/f'part-{i}.json.gz',rows)
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
