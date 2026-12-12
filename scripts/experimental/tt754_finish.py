"""Reproduce the historical extension, playing start 20 without a frozen donor."""
from unittest.mock import patch
import sys
from . import tt754_independent as I
from .tt4_transfer_trial import _read,_hash

P = I.P


def finish(role):
    assert role in ('carry','reset')
    with P.M.context(),P.C.context(),P.context():
        if not P.T.path(role,20).exists():
            # Only restrict the outer start range in P.run.
            with patch.object(P,'range',lambda i,n,k:range(i,min(n,20),k),create=True):
                P.run(role,True)
            # I.independent initializes the worker once when run separately.
            with patch.object(I.L.S.C,'worker',lambda _:None):
                I.independent(role)
        else:
            z = _read(P.T.path(role,20))
            assert z['protocol']==_hash(P.PLAN) and z['independent'] and z['reused']==0
            P.run(role,True)


if __name__=='__main__':
    finish(sys.argv[1])
