import json
import numpy as np
from scripts.continual import release_risk as fit


def test_paired_losses_count_and_group_guard():
    x = np.zeros((3,8,3,11))
    x[:,:,0,0] = x[:,:,1,0] = 1
    x[:,0,1,0] = 0
    y = fit.loss_guard(x,np.arange(8)%4)
    assert y[0]==0 and y[2]<y[1]<0
    np.testing.assert_allclose(fit.loss_guard(x[::-1],np.arange(8)%4),y)


def test_position_cost_per_condition():
    data = json.loads(fit.MODEL.read_text())
    for part in ('practice','screen'):
        doc = data[part]
        d = np.array(doc['details'])
        np.testing.assert_allclose(doc['all']['accel'],d[:,:,:,3].mean(1))
        assert doc['all']['hits']==d[:,:,:,:3].sum((1,3)).tolist()
    assert data['screen']['all']['hits'][0][:2]==[26,25]
