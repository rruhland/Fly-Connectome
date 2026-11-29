"""A paid-source precontact-only prototype and bounded stock fork."""

import numpy as np

from scripts.experimental import tt206_paid_low_preparation as t
from scripts.experimental.tt4_transfer_trial import _read


def test_anonymous_prototype_contains_only_completed_preimpact_increments():
    p=_read(t.PLAN)
    for group in p['donors'].values():
        a=group['source_preparation_audit']; d=np.asarray(group['roots']['increments'])
        assert d.shape==(4,7,5)
        assert all(k+n<a['contact_clock'] for k,n in zip(a['tick'],a['kept'],strict=True))
        assert all(not np.any(d[j,n:]) for j,n in enumerate(a['kept']))
    assert len({d['id'] for d in p['cases']+p['retention']})==7


def test_bounded_change_does_not_substitute_donor_finish_or_trigger_on_routine():
    p=_read(t.PLAN); l=p['donors']['mounted-lesson']['roots']; a=l['readouts'][1]
    q=np.r_[a[6:11],0.]; ref=q+np.r_[a[11:16],0.]
    x=np.array(a[:6]); k,why=t.retrieve(l,x,q,ref)
    assert k is not None and why is None
    x[2]+=.25
    assert t.retrieve(l,x,q,ref)==(None,'not_public_low')
    a=np.zeros((21,6)); b=t.adapt(a,np.ones((7,5))*.09,np.ones(6)*-1,np.ones(6))
    assert np.max(abs(a-b))<=.1801 and np.array_equal(a[14:],b[14:])
    assert np.array_equal(a[:,5],b[:,5])
