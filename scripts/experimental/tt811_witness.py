"""Check the first qualifying live TT811 streak with the independent court."""
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

from . import tt811_fresh_intercept as J, tt786_witness as W
from .tt4_transfer_trial import _read,_hash,_write


def check(i):
    with J.context(),patch.object(J.F,'WARM',J.WARM):
        W.check(i)
        f = J.ROOT/f'verified-{i:02}.json'
        s = _read(f)
        s['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = _hash(Path(__file__))
        assert all(_hash(Path(k))==v for k,v in s['pins'].items())
        assert J.F.resolve('carry',i)[1]['role']=='carry'
        _write(f,s)


def follow():
    for i in range(J.N):
        f = J.ROOT/f'carry-{i:02}.json.gz'
        while not f.is_file():
            sleep(5)
        g = _read(f)
        assert g['protocol']==_hash(J.PLAN) and not g['donor'] and g['complete']
        if g['returns']>=100:
            check(i)
            return
    print('No primary streak reached 100.')


if __name__=='__main__':
    follow() if sys.argv[1]=='follow' else check(int(sys.argv[1]))
