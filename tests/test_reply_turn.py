import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.continual.reply_turn import ROOT, deadline, latest, read, spare


def test_reversal_before_velocity_and_missing_packet():
    a = [0.,.98,1.,0.,2.,0.]
    b = [0.,.94,1.,0.,1.,0.]
    c = [0.,.91,1.,0.,-2.,0.]
    assert read([a,b,c], True)[0] == 1
    assert read([a,b,c], False)[0] == 2
    assert read([a,None,b], True) == (None,None)
    np.testing.assert_array_equal(read([a,b],True)[1],read([a,b,c],True)[1])


def test_prefix_travel_bound():
    q = [[None,None,None,[x,0]] for x in [0,1,1,1]]
    result = deadline(q,0,2,3,[3,0],np.ones(2))
    assert result == dict(deadline=1,debt=[1.,0.])
    assert spare([1,0],[3,0],2,np.ones(2)) == 0


def test_latest_requires_all_heights():
    case = dict(times=dict(a=4,b=6,c=5),attempts=dict(
        a=dict(wins=[1,1,1]),b=dict(wins=[1,0,1]),c=dict(wins=[1,1,1])))
    assert latest(case) == 5


def test_evidence():
    result = json.loads((ROOT/'results.json').read_text())
    for name,value in result['pins'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value
    rows = [r for r in result['rows'] if 'latest' in r]
    assert len(rows)==24 and all(r['latest'] < r['turn'] for r in rows)
    assert sum(r['deadline'] < r['turn'] for r in rows)==14
    assert result['report']['later']['first']['carry']['correct']==92
    assert [s['gain'] for s in result['report']['second'] if not s['won']]==[0,0,0]
