"""Resume sealed TT490 with portable scalar auditing, without changing reward rules."""
from argparse import ArgumentParser
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import tt490_reward_fit as fit, tt490_reward_transfer as held
from .tt4_transfer_trial import _read,_write


def portable(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:portable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [portable(v) for v in x]
    return x


def save(path,data):return _write(path,portable(data))


class NumericCounter(Counter):
    def update(self, iterable=None, **kw):
        # NumPy bool (+) would count repeated true conditions as logical OR.
        return super().update(portable(iterable),**portable(kw))


def run(cores):
    fit.seal()
    if not fit.MODEL.exists() or not _read(fit.MODEL)['locked']:
        # Normalize only on disk. The sealed fitter still operates on exactly
        # the same mathematical labels and addressed inputs in memory.
        with patch.object(fit,'_write',save),patch.object(fit,'Counter',NumericCounter):fit.course(cores)
    try:
        return held.assess(cores)
    except ValueError as e:
        # A live worker can return tuple-valued native fields that publish as
        # canonical JSON lists. Re-adjudicate the complete saved role files,
        # preserving every exact parity check on the normalized record.
        if str(e)!='Unchanged original DeepField does not reissue the historical raw control':raise
        if len(_read(fit.POINTS)['rows'])!=2*fit.c.N['held'] or len(_read(held.KEPT)['rows'])!=2*len(fit.c.seal()['protected']['assessment']):raise
        return held.assess(cores)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=p.parse_args();run(a.cores)
