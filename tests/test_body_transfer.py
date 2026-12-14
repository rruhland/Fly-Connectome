import numpy as np
from scripts.continual import body_score as score


def test_displacement_respects_subset_and_original_index():
    y = np.zeros((8,2,4),bool)
    y[6,0,-1] = y[5,1,-1] = y[2,1,-1] = True
    y[7,1,2] = True
    data = score.comparison(y,np.array([5,6,7]))
    assert data['gained']==[5] and data['lost']==[6]
    assert data['delta']==0 and not data['beats_all']


def test_all_heights_reconstruct_and_restore_standard_labels():
    r = score.report()
    assert r==score.read(score.ROOT/'results.json')
    assert r['data']['rapid_low']['paired']['delta']==24
    assert r['data']['rapid_upper']['n']==27
    assert r['data']['other']['n']==142
