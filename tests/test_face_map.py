import numpy as np
from scripts.continual import face_map as p,face_score as s


def test_face_fit_recovers_constant_offset_and_normal():
    keys = np.tile(np.array([-.3,1.1,.35,.2,-3.,1.])/p.w.SCALE,(3,1))
    depth = np.array([-1.4,-1.5,-1.65])
    xy,_ = p.features(keys,depth)
    poses = np.c_[xy[:,0]+.01,depth,xy[:,1]-.02,np.tile([0.,.8,.6],(3,1))]
    desired = p.predict(p.fit(keys,poses),keys[0],depth[0])
    np.testing.assert_allclose(desired,poses[0])


def test_held_launch_prediction_does_not_consult_same_launch():
    keys = np.tile(np.arange(1.,7.),(4,1))
    poses = np.tile([.1,-1.5,1.,0.,1.,0.],(4,1))
    ids = np.array([1,1,2,3])
    ref = p.practice_errors(keys,poses,ids)
    poses[1,0] += 1.
    np.testing.assert_array_equal(p.practice_errors(keys,poses,ids)[0],ref[0])


def test_replicated_stability_required_even_with_nominal_gains():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert not r['advance']
    assert r['groups']['higher']['legal']['count']==[3,3,11,9,5,4]
    assert r['groups']['cl048']['stable']['count'][2]==0
    assert r['groups']['cl064']['stable']['count'][2]==5
