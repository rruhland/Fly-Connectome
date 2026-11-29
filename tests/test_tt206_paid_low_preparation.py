"""A paid-source precontact-only prototype and bounded stock fork."""

import numpy as np

from scripts.experimental import tt206_paid_low_preparation as t
from scripts.experimental.tt4_transfer_trial import _hash,_read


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


def test_twelve_paid_or_missed_physical_prefixes_fail_the_retention_gate():
    p=_read(t.PLAN); d=_read(t.OUT); u=_read(t.ROOT/'summary.json')
    assert d['complete'] and len(d['rows'])==len(p['cases'])==4
    assert u['validated_physical']==_hash(t.OUT) and not u['advance']
    assert u['mounted_gains']==u['mounted_routine_losses']==[]
    assert sum(len(x['actions']) for r in d['rows'] for x in r['arms'].values())==1545
    for row in u['outcomes']:
        m=row['arms']['mounted-lesson']; a=row['arms']['stock']
        assert a['paid']==m['paid']==(row['role']=='routine')
        assert a['answered']==m['answered']==(row['role']=='routine')
        assert not m['admitted'] and m['actual_divergence'] is None
    nominated=u['outcomes'][1]['arms']['centered-lesson']
    assert nominated['admitted'] and nominated['at']==65 and nominated['actual_divergence'] is None
