"""Achieved-cell diversity under the same early signed controls."""

import numpy as np

from scripts.experimental import tt214_achieved_repertoire as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_both_searches_use_official_signed_rates_and_equal_capacity():
    stock=np.zeros((t.MOVE,6));stock[:,5]=.07
    out=t.path(stock,np.ones(len(t.Z0)))
    assert np.max(abs(out[:,:5]))<=.8 and np.array_equal(stock[:,5],out[:,5])
    arr=[dict(key=str(j),bin=(j//5,),quality=float(j)) for j in range(400)]
    global_, divers=(t.champion(arr,k) for k in t.MODES)
    assert len(global_)==len(divers)==t.CAPACITY
    assert len({v['bin'] for v in global_})<len({v['bin'] for v in divers})==t.CAPACITY
    assert all(r['quality']%5==0 for r in divers)


def test_one_routine_and_two_independent_native_low_stops():
    p=_read(t.PLAN)
    assert [c['id'] for c in p['cases']]==[13509,3821,4790]
    assert p['cases'][0]['lane']=='routine' and p['cases'][0]['h_m']>=1.047
    assert all(c['old_own']==0 and c['h_m']<1.0 for c in p['cases'][1:])
    assert p['cases'][1]['lane']=='central-low'
    assert p['costs']['per_method']==224


def test_actual_receipt_keeps_every_assigned_seed_and_both_failed_low_searches():
    d,s=_read(t.OUT),_read(t.SUMMARY)
    assert d['complete'] and s['complete_assigned'] and not s['advance']
    assert d['protocol']==s['protocol']==_hash(t.PLAN) and s['tape']==_hash(t.OUT)
    assert len(d['rows'])==3 and s['new_complete_games']==0
    exact_executions=0
    for j,r in enumerate(d['rows']):
        assert r['actual']['stock']['exact_stock_event_prefix']
        p,g=(r['search'][m] for m in t.MODES)
        assert g['stages'][-1]['occupied']>p['stages'][-1]['occupied']
        assert p['history'][:t.PILOT]==g['history'][:t.PILOT]
        for m,record in r['search'].items():
            assert len(record['history'])==record['exact_distinct_issued']==t.N
            a=r['actual'][m]
            assert a['matched_far_hit'] and a['matched_near_bounce'] and a['exact_original_receive_line']
            assert a['clearance']['penetration_samples']==0
            assert t.qualify(a)==(j==0)
            if j:
                assert not a['landed'] and record['legal']==0
                assert all(h['radial']>=.045 for h in record['history'] if h['touch'])
        exact_executions+=sum('shared_execution' not in a for a in r['actual'].values())
    assert exact_executions==8
