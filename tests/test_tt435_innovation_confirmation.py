import numpy as np

from scripts.experimental import tt435_innovation_confirmation as f


def test_confirmation_assignment_fresh_from_two_current_tt435_sets():
    p=f.seal();old=f.t.seal()
    d=[z['id'] for z in p['assessment']]
    used={z['id'] for w in old['decks'].values() for z in w['assessment']}
    assert len(d)==len(set(d))==24 and not (set(d)&used)
    assert set(f.ROLES)=={'warm','archive','pooled','cold','frozen'}


def test_preserved_archive_in_absence_of_local_new_error():
    d=f.t.initial();x=d['outcome'][0];q=np.asarray(d['body'][0]['key']);k=np.asarray(x['key'])
    learner=f.Innovation(d['outcome'],d['body'],[],[])
    reference=f.t.Effect(d['outcome'],d['body'])
    a,p=learner.act(k,q);b,_=reference.act(k,q)
    assert np.allclose(a,b,atol=1e-15,rtol=0.) and p['innovation_norm']==0.
    cold=f.Innovation([],[],[],[])
    assert np.array_equal(cold.act(k,q)[0],np.zeros(5))


def test_missing_optical_innovation_is_masked_and_new_rows_have_physical_axes():
    p=f.actor('warm')
    assert np.isfinite(p.delta[:,0]).all()
    assert p.delta.shape==(25,2) and p.u.shape==(25,5)
    assert np.any(~np.isfinite(p.delta[:,1]))
    assert np.allclose(np.sum(abs(p.u)>1e-10,axis=1),1.)
