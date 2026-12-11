"""Give each launch a fresh TT478 context, as required by snapshot runtime checks."""
import sys
from unittest.mock import patch

from . import tt616_retained_shots as T


def run(part):
    # The original loop shared the context and stopped after each worker's first receipt.
    # Scope only the outer loop's iterator so its body and registered policy are unchanged.
    enabled = T.A.S.C.NEAR.local.partner.enabled
    def cases(*args):
        for i in range(*args):
            with enabled([]):
                yield i
    from contextlib import nullcontext
    with patch.object(T,"range",cases,create=True),patch.object(T.A.S.C.NEAR.local.partner,"enabled",nullcontext):
        T.run(part)


if __name__=="__main__":
    run(int(sys.argv[1]))
