"""Resume TT764 through a legacy progress print expecting a role field."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt764_depth_response as D
from .tt4_transfer_trial import _read,_hash

W = D.W


def run(part):
    p = W.check()
    lesson = D.prior()
    with patch.object(D.P.Motor,'lesson',lesson,create=True):
        while True:
            missing = [D.ROOT/D.V.path(c).name for c in p['jobs'][part]
                       if not (D.ROOT/D.V.path(c).name).exists()]
            if not missing:
                return
            try:
                W.run(part)
            except KeyError as exc:
                trace = exc.__traceback__
                while trace.tb_next:
                    trace = trace.tb_next
                if exc.args!=('role',) or trace.tb_lineno!=152 or not missing[0].exists():
                    raise
                assert _read(missing[0])['protocol']==_hash(D.PLAN)
                print('wrote',missing[0],flush=True)
                # Keep the existing process-local court across shards of a single worker.
                with patch.object(D.S.C,'worker',lambda _:None):
                    return run(part)


if __name__=='__main__':
    with patch.multiple(W,ROOT=D.ROOT,PLAN=D.PLAN,branch=D.branch):
        run(int(sys.argv[1]))
