import json
import gzip
from pathlib import Path

import numpy as np

from scripts.continual import trust_receipt as m


def test_wait_for_two_complete_measurements():
    state = m.Store()
    run = m.Motion(state)
    u = np.ones(3)
    run.read(0*u,u)
    run.read(u,u)
    assert state.n==0
    item,f = run.read(4*u,u)
    assert state.n==1
    np.testing.assert_array_equal(item.recalled,4*u)
    run.read(8*u)
    run.read(13*u)
    assert state.n==3
    np.testing.assert_array_equal(state.data[:3,20], [4.,7.,9.])


def test_no_response_across_a_boundary():
    state = m.Store()
    q = np.zeros(3)
    m.Motion(state).read(q,q)
    m.Motion(state).read(q+10,q)
    assert state.n==0


def test_better_forecast_earns_more_influence():
    act = m.Choice(np.zeros(7),np.zeros(3),np.ones(3),.25)
    bank = np.zeros((20,7))
    for target,value in [(1.,1.),(-1.,0.),(.7,.7)]:
        rows = np.array([act.receipt(np.full(3,target))]*20)
        assert m.reliance(act,bank,rows)==value


def test_equal_forecasts_cannot_teach_a_preference():
    a = m.Choice(np.zeros(7),np.zeros(3),np.zeros(3),.3)
    assert m.reliance(a,np.zeros((2,7)),np.stack([a.receipt(np.ones(3))]*2))==.3


def test_unlabelled_online_queries_reproduce_both_first_and_last_blocks():
    from scripts.continual import trust_receipt_score as s
    records = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    files = []
    data,_ = s.streams(files)
    store = m.Store()
    j = 0
    for i,(_,_,_,_,u,q) in enumerate(data):
        runner = m.Motion(store)
        for step,x in enumerate(q/s.old.STEP):
            # The same interface can also issue the unsupported final query.
            result = runner.read(x,u[step]/s.old.STEP if step<len(u)-1 else None)
            if result is not None:
                row = records['rows'][j]
                item,fraction = result
                assert row['m']==i and row['i']==step
                np.testing.assert_allclose(item.blend(fraction),row['p'][3],atol=1.e-8)
                j += 1
    assert j==7125 and store.n==j
