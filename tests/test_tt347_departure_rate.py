import numpy as np
import pytest

from scripts.experimental import tt347_departure_rate as t


def test_public_goal_pairing_requires_a_powered_answer():
    msg=[(-1,1.),(1,2.),(-1,3.),(-1,4.),(1,5.)]
    assert list(t.paid_events(msg))==[(1.,2.,3.)]


def test_current_six_vector_hits_the_selected_goal_depth():
    x=np.array([.26,-1.1,.93,.41,-3.15,2.])
    depth=-1.53
    clock,pose=t.projection(x,depth)
    assert 6<=round(clock/t.DT)<=12
    assert pose[1]==pytest.approx(depth,abs=1e-7)


def test_physical_assignment_sealed_and_public_activation_reads_no_later_samples():
    doc=t._read(t.PLAN)
    earned=t._read(t.ACQUIRED)
    assert {r['id'] for r in doc['cases'] if r['activation'] is None}=={3397}
    assert len(earned['goals'])==96
    assert all('native' not in k for g in earned['goals'] for k in g)
    e=next(c for c in doc['cases'] if c['id']==10400)
    d=t.old.held_stream(e)
    exp=e['activation'];k=exp['tick']
    d['x'][k+1:]=np.nan
    d['q'][k+1:]=np.nan
    del d['row'],d['u']
    got,_=t.activate(d,e['leg'],earned['goals'])
    assert got==exp


def test_rate_effect_on_all_eight_reported_endpoints():
    res=t._read(t.ROOT/'endpoint-results.json')
    assert res['rate_hypothesis_supported'] and len(res['rate_both_wins'])==7
    assert res['eligible']==res['assigned']==8
    assert res['protocol_sha256']==t._hash(t.bench.PLAN)
    for id,sha in res['receipts'].items():
        f=t.ROOT/'endpoints'/f'{id}.json'
        assert t._hash(f)==sha
        branch=t._read(f)['roles']
        assert len({d['start_native_sha256'] for d in branch.values()})==1
        assert all(d['metrics']['horizon_finished'] for d in branch.values())


def test_paid_control_preserved_and_no_hidden_rescue():
    res=t._read(t.ROOT/'physical-results.json')
    assert res['protocol_sha256']==t._hash(t.PLAN)
    assert res['assigned']==4 and res['treated']==3 and res['paid_preserved']
    assert not res['joint_hypothesis_and_physical_witness'] and not res['rate_only_powered_saves']
    for g in res['rows']:
        if not g['applied']:
            assert g['id']==3397
            continue
        f=t.ROOT/'departures'/f'{g["id"]}.json'
        assert t._hash(f)==g['receipt_sha256']
        data=t._read(f)
        roles=data['roles']
        assert data['stock_exact'] and len({v['initial_native_sha256'] for v in roles.values()})==1
        a,b,c=(roles[k] for k in t.ROLES)
        assert c['terminal']['rms_dq']<b['terminal']['rms_dq']
        if g['label']=='paid_control':
            assert all(v['paid'] is not None and v['powered_answer'] is not None for v in roles.values())
        else:
            assert all(v['touched'] is not None and v['paid'] is None for v in roles.values())
