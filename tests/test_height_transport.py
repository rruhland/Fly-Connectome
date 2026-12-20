import numpy as np
from scripts.continual import height_transport as job


class Linear:
    def tangent(self,q):
        return np.vstack((np.eye(5),np.zeros(5)))


def test_pure_translation():
    code = np.zeros((3,4,5))
    stride = np.ones(5)
    ticks = np.array([4,12,16])
    field = job.field(Linear(),np.zeros(5),stride,ticks,16,code)
    np.testing.assert_allclose(field[:,0,2],np.array([1/3,1,1])/1.0001)
    np.testing.assert_allclose(field[-1,1:],0.)
    np.testing.assert_allclose(field[:,1],0.)
    np.testing.assert_allclose(field[:,:,[0,1,3,4]],0.)
    assert not code.any()
