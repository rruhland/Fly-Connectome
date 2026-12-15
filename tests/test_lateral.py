import numpy as np
from scripts.continual import lateral as job,lateral_score as score


def test_projected_travel_changes_side_without_changing_similarity():
    keys = np.array([[2.,14.,7.,1.,-4.,1.]])
    depth = np.array([-1.73])
    old,x = job.original(keys,depth)
    new,z = job.aligned(keys,depth)
    np.testing.assert_array_equal(x,z)
    np.testing.assert_allclose(new[:,0],[-.25])
    np.testing.assert_array_equal(new,old*[-1,1])


def test_alignment_prediction_and_stroke():
    result = score.report()
    assert job._read(job.ROOT/'results.json')==result
    assert result['practice']['before']['x_mae']>result['practice']['after']['x_mae']
    assert not result['advance']
    assert result['groups']['all']['all_nine']['counts']==[2,0]
