"""Use the TT817 native broad-practice verifier against TT856."""
from unittest.mock import patch
from . import tt817_mixed_audit as A, tt856_broad_transfer as T


if __name__=='__main__':
    T.check()
    with patch.multiple(T.P,ROOT=T.ROOT,PLAN=T.PLAN):
        A.run(1)
