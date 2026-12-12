"""Resume TT1535 with one opponent helper context per independent trial."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1535_opening_probe as M
from .tt4_transfer_trial import _hash, _write


def run(slot):
    trial = M.trial

    def isolated(a,*args):
        with M.R.S.C.NEAR.local.partner.enabled([]):
            return trial(a,*args)

    with patch.object(M,'trial',isolated):
        M.run(slot)
    _write(M.ROOT/'context.json',dict(runner=_hash(Path(__file__)),
           summary=_hash(M.ROOT/'summary.json'),plan=_hash(M.PLAN),
           reason='TT524 found prior-launch helper records before saving slot six. '
           'Open one native helper context per trial for independent points. '
           'Retain verified slots zero through five.'))


if __name__=='__main__':
    run(sys.argv[1])
