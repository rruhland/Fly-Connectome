"""CL719. Same camera and motor as CL718, fresh release histories."""
from pathlib import Path
from time import process_time
import sys
from . import exposure_play as play

ROOT = Path('artifacts/cl719_observed_effect')
ROLES = ('online','clock','requested','frozen','constant','reverse')


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start = process_time()
    rows = []
    with play.engine('impact_receipt') as step:
        for flex in (False,True):
            for role in ROLES:
                record = play.trial(71901+index,role,'moved' if index%2 else 'fast',flex,model,step)
                rows.append(record)
                print(index,flex,role,[(round(h['speed']*1000),round(h['rise']*1000))
                                       for h in record['contacts'][:5]],flush=True)
    play.save(ROOT/f'case-{index}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
