"""Preserve TT1381 protocol, use archived baseline encoders through the readout."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1381_motor_readout as E
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1382_measure_response')
PLAN = ROOT/'protocol.json'
original = E.X.raw


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and not (E.ROOT/'summary.json').exists()
    p = _read(E.PLAN)
    p['pins'].update({str(Path(__file__).resolve().relative_to(Path.cwd())):_hash(Path(__file__)),
                      str(E.PLAN):_hash(E.PLAN)})
    p['repair']='Original length assertion stopped before scoring. Use saved public body ' \
        'through +10 for both readouts, avoiding any change of horizon on a shortened ' \
        'isolated referee trace. Check for matching encoders and refs through +10. ' \
        'Both use identical commands before +10. Native encoder feedback thereafter.'
    _write(PLAN,p)


def aligned(m,mem,w,tape,mode,trace=None):
    if trace is None:
        return original(m,mem,w,tape,mode)
    archived = np.zeros_like(trace)
    for j,t in enumerate(w['ticks'][6:]):
        if j>=len(archived):
            break
        archived[j,6:11] = t['q'][:5]
        if j:
            archived[j-1,11:16] = t['ref'][:5]
    np.testing.assert_allclose(archived[:5,6:11],trace[:5,6:11],rtol=0,atol=1.e-8)
    np.testing.assert_allclose(archived[:4,11:16],trace[:4,11:16],rtol=0,atol=1.e-8)
    return original(m,mem,w,tape,mode,archived)


def run(slot):
    with patch.multiple(E,PLAN=PLAN,ROOT=ROOT),patch.object(E.X,'raw',aligned):
        E.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
