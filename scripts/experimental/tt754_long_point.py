"""Continue the same assignments past the original non-scoring clock cutoff."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt754_tolerance_course as P
from .tt4_transfer_trial import _hash,_write,_read

S = P.M.A.S
LIMIT = 1_000_000


def extend(cmd):
    worker = S.C.worker
    start = process_time()
    def setup(cores):
        worker(cores)
        a = S.M.WORLD[0][0]
        old = a.max_steps
        assert old==24000
        a.max_steps = LIMIT
        exchange = a.exchange
        def step(*args,**kwargs):
            result = exchange(*args,**kwargs)
            t = round(a.data.time/a.control_dt)
            if t>0 and t%5000==0:
                log = dict(protocol=_hash(P.PLAN),wrapper=_hash(Path(__file__)),original=old,
                           ceiling=LIMIT,tick=t,cpu=process_time()-start,
                           legal=sum(e['kind']=='legal_return' and e['side']==1 for e in a.events)-1)
                _write(P.ROOT/f'progress-{cmd}.json',log)
                print(cmd,t,log['legal'],flush=True)
            return result
        a.exchange = step
    with P.M.context(),P.C.context(),P.context(),patch.object(S.C,'worker',setup):
        P.run(cmd,True)


if __name__=='__main__':
    extend(sys.argv[1])
