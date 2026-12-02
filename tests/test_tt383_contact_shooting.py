import numpy as np

from scripts.experimental import tt383_contact_shooting as trial
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_compiled_rate_knots_stay_inside_stock_slew_and_axes():
    stock=np.zeros((trial.H,6)); ref=np.zeros(6); step=np.full(6,.08)
    params=np.array([[10.]*10,[-10.]*10])
    goal=trial.compile_rates(stock,ref,step,(-np.ones(6),np.ones(6)),trial.basis(.2),params)
    rows=np.concatenate((np.zeros((2,1,6)),goal),axis=1)
    assert np.max(abs(goal))<=1
    assert np.max(abs(np.diff(rows,axis=1)))<=.064+1.e-14
    assert np.count_nonzero(goal[:,:,:5]) and not np.any(goal[:,:,5])


def test_public_open_flight_is_not_a_referee_flag():
    p=np.array([.02,-1.40,1.12]); left=trial.open_flight(p,np.array([.1,-2.,2.])); right=trial.open_flight(p,np.array([.1,4.,2.55]))
    assert left[1]<0 and left[2]<0
    assert right[1]>0 and right[2]>0


def test_completed_pilot_preserves_paid_and_no_treatment_without_supported_candidate():
    d=_read(trial.RESULT)
    assert d['protocol']==_hash(trial.PLAN) and d['complete']
    assert [(r['id'],r['leg']) for r in d['rows'][:2]]==list(trial.FIXED)
    for r in d['rows']:
        assert r['physical_sha256']==_hash(trial.ROOT/f'{r["id"]}.json.gz')
        assert r['exact_incoming'] and r['stock_unmodified'] and r['target']==r['ordinary']
    bad=d['rows'][:2]; paid=d['rows'][2]
    assert all(len(r['search'])==1 and r['search'][0]['nominal_credible']==0 for r in bad)
    assert paid['assignment_guard'] and paid['target']['answered'] and not paid['search']
