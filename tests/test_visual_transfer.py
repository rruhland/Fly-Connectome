import numpy as np
from scripts.continual import visual_transfer as job, visual_score


def test_registration_uses_only_its_public_inputs(monkeypatch):
    table = job.v.report()
    def disallow(*args):
        raise AssertionError('ground truth accessed')
    monkeypatch.setattr(job.v,'rotation',disallow)
    np.testing.assert_array_equal(job.registration('nominal',None,None,None),np.eye(3))
    for i,row in enumerate(table['rows']):
        with np.load(job.ROOT/f'frame-{i}.npz') as f:
            first = f['rgb']
        # First-frame baseline has no access to the shifted table images or slot.
        estimate = job.registration('first',None,{'reference':table['reference']},first)
        carry = job.registration('carry',i,{'rows':table['rows']},None)
        np.testing.assert_array_equal(carry,row['estimate'])
        for result in [estimate,carry]:
            np.testing.assert_allclose(result.T@result,np.eye(3),atol=1.e-12)
            np.testing.assert_allclose(np.linalg.det(result),1.)
        assert not np.allclose(carry,estimate)


def test_first_drop_scores_from_registration_and_flights():
    out = visual_score.report()
    assert out==job.read(job.ROOT/'results.json')
    assert out['tens']==dict(nominal=2,carry=3,first=4,exact=3)
    assert not out['advance'] and not out['earlier_advantage']
