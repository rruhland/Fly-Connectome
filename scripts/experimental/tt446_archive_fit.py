"""Preserve ordinary integer count semantics in a sealed TT446 fit."""
from collections import Counter
from collections.abc import Mapping

import numpy as np

from . import tt446_late_footprint as t
from .tt431_archive_io import write


class IntegerCounts(Counter):
    def update(self, iterable=None, /, **kw):
        if isinstance(iterable, Mapping):
            # A NumPy boolean does not add like a Python boolean. Coerce each
            # observation before reducing actual counts, then encode losslessly.
            iterable={k:int(v) if isinstance(v,(np.bool_,np.integer)) else v for k,v in iterable.items()}
        return super().update(iterable,**kw)


if __name__=='__main__':
    t.Counter=IntegerCounts
    t._write=write
    t.fit()
