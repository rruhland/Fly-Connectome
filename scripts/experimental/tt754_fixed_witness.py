"""Independent native verification of a separate fixed-controller comparison."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt754_report as R
from .tt4_transfer_trial import _read,_write,_hash

P = R.P


def verify(i):
    with P.M.context(),P.C.context(),P.context():
        f = P.T.path('frozen',i)
        s = _read(f)
        assert s['role']=='frozen' and s['complete'] and s['protocol']==_hash(P.PLAN)
        # TT613 originally handles carried games. Preserve the separate role and filename.
        def save(_,v):
            assert v['source']==_hash(f) and v['returns']==s['returns']
            for point in v['points']:
                point['role'] = 'frozen'
            v.update(role='frozen',wrapper=_hash(Path(__file__)))
            _write(P.ROOT/f'fixed-witness-{i:02}.json.gz',v)
        with patch.object(P.T,'path',return_value=f),patch.object(R.W,'_write',save):
            R.W.verify(i)


if __name__=='__main__':
    verify(int(sys.argv[1]))
