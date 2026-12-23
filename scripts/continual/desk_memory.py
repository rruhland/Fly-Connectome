"""CL722. Drop, restart from serialized public statistics and switch silently."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import process_time
from . import exposure_play as play
from .identity_gap import Identity

ROOT = Path('artifacts/cl722_desk_memory')
ROLES = ('carry','body','effect','reset','fixed')


@contextmanager
def exchange(memory, changed):
    with play.engine('desk_memory') as engine:
        def step(role, sample):
            return engine(dict(role=role,memory=memory,swap=changed) if role else None, sample)
        yield step, lambda:engine('save',None)


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start = process_time()
    rows = []
    memories = {k:{} for k in ROLES}
    for slot,changed in enumerate((False,True,True,False)):
        seed = 72201+4*index+slot
        for role in ROLES:
            with exchange(memories[role],changed) as (step,save):
                row = play.trial(seed,role,'moved' if changed else 'fast',True,model,step,
                                 gate_type=Identity,frequency=1.27 if changed else 1.)
                row['memory'] = memories[role] = save()
            rows.append(row)
            print(seed,role,[round(1000*h['speed']) for h in row['contacts'][:3]],flush=True)
    play.save(ROOT/f'case-{index}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
