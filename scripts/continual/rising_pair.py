"""CL720. Recheck new optical access on separate release histories."""
from pathlib import Path
import sys
from time import process_time
from . import exposure_play as play

ROOT = Path('artifacts/cl720_rising_pair')
ROLES = ('two','three','first','table','fixed')


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    rows = []
    start = process_time()
    with play.engine('rising_pair') as step:
        for flex in (False,True):
            for role in ROLES:
                record = play.trial(72001+index,role,'moved' if index%2 else 'fast',flex,model,step)
                rows.append(record)
                print(index,flex,role,[(round(h['speed']*1000),round(h['rise']*1000))
                                       for h in record['contacts'][:4]],flush=True)
    play.save(ROOT/f'case-{index}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
