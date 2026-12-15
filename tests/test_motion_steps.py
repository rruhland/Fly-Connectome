import numpy as np
from scripts.continual import motion_steps as model, diverse_practice as practice


def test_accumulated_learning_matches_batch_with_truncated_records():
    rng = np.random.default_rng(114)
    q = rng.normal(size=(5,22,5))*.02
    r = rng.normal(size=q.shape)*.04
    q[0,17:] = np.nan
    a,b = model.Motion(),model.Motion()
    a.update(q,r)
    for i in range(5):
        b.update(q[i],r[i])
    assert a.samples==b.samples==95
    np.testing.assert_allclose(a.xx,b.xx,atol=1.e-10)
    np.testing.assert_allclose(model.rollout(a,q[:,0],q[:,1],r[:,:8]),
                               model.rollout(b,q[:,0],q[:,1],r[:,:8]),atol=1.e-9)


def test_coverage_and_ablation_dose():
    y = np.tile(np.arange(103)[:,None]%3==1,(1,9))
    bank = []
    for j in range(9):
        a,sets = practice.schedules(y,j)
        bank.append(a)
        assert len(sets['wins'])==len(sets['faults'])==len(sets['half'])==16
        assert not set(sets['wins'])&set(sets['faults'])
        assert y[sets['half'],a[sets['half']]].sum()==8
    assert np.all(np.sort(bank,axis=0)==np.arange(9)[:,None])


def test_diversity_advantage_on_withheld_motors():
    r = practice.report()
    assert r['advance'] and not r['complement']
    for g in r['panels'][:2]:
        assert g['diverse']['103'][0]<g['diverse']['32'][0]<g['diverse']['8'][0]
