"""CL309. Retest CL308 at normal delivery on the remaining CL306 launches."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import arrival_feedback_score as audit
from .arrival_feedback_score import work,servo,base,drop,cap,digest,_read,_write

ROOT = Path('artifacts/cl309_arrival_repeat')


def run(slot):
    begin = process_time()
    path = cap.repeat.ROOT/f'case-{slot}.json.gz'
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),Path(servo.__file__),Path(work.__file__),
             Path(cap.__file__),Path(audit.__file__)}
    rows = []
    with cap.environment(slot,files) as (arm,player,offset,data,execute):
        for r in _read(path)['rows'][slot::4]:
            s,h = data[r['launch']]
            assert h==r['h']
            rows.append(work.play(execute,s,arm,player,h,offset,r,0))
            print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-begin,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
