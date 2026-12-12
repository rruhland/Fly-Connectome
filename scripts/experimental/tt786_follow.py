"""Optional scheduling for TT786 controls. Wait for the same-index live record."""
import sys
import time
from unittest.mock import patch
from . import tt786_fresh_clock as M


def follow(role,slot):
    assert role in M.ROLES[1:] and slot in range(4)
    path = M.path
    worker = M.S.C.worker
    def after_primary(name,i):
        f = path(name,i)
        if name=='carry':
            while not f.is_file():
                time.sleep(5)
        return f
    with M.context(),patch.object(M,'path',after_primary),patch.object(M.S.C,'worker',lambda _:worker([slot])):
        M.run(role)


if __name__=='__main__':
    follow(sys.argv[1],int(sys.argv[2]))
