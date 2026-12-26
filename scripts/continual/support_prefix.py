"""CL1458. Recover CL1442 prefixes without modifying the original motor."""
import json
from pathlib import Path
import resource
import sys
from time import process_time
from unittest.mock import patch

ROOT = Path('artifacts/cl1458_support_hold')
SOURCE = Path('artifacts/cl1442_renew_motion')
PANELS = ('cl1434','cl1420')


def cpu():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def recover(panel,mode,room):
    from . import renew_motion as trial, response_choice as source
    with trial.condition(panel,mode) as run:
        path = run.path(room)
        expected = SOURCE/panel/mode/'local'/f'part-{room}.json.gz'
        assert path==expected
        with patch.multiple(source,run=run,AUDIT=path.parent/'audit.json'),patch.object(run,'path',lambda _:path):
            rows,_ = source.capture(room)
    assert len(rows)==8 and all('params' in r for r in rows)
    return rows


def main(mode):
    from . import sliding_impact as fork
    assert mode in ('vision','frozen')
    with fork.runtime() as test:
        for panel in PANELS:
            for room in range(4):
                dest = ROOT/f'{panel}_{mode}_{room}.json'
                if dest.exists():
                    continue
                rows = recover(panel,mode,room)
                result = dict(rows=rows,check=fork.verify(test,rows))
                with dest.open('x') as f:
                    f.write(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
                print(dest,result['check'],round(cpu(),3),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
