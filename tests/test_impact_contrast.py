import numpy as np
from scripts.continual import impact_contrast as impact,repeat_contact_score as repeat


def test_recovery_of_local_speed_and_symmetric_product_rule():
    rng = np.random.default_rng(44)
    def state():
        f,r,a,c,v,e = rng.normal(size=(6,9,3))
        f /= np.linalg.norm(f,axis=1,keepdims=True)
        rel = c+np.cross(a,r)-v
        return dict(face=f,arm=r,angular=a,center=c,incoming=v,relative=rel,rest=e,
                    out=v+impact.GAIN*f*impact.dot(f,rel)+e)
    a,b = state(),state()
    ab,ba = impact.pieces(a,b),impact.pieces(b,a)
    np.testing.assert_allclose(sum(ab.values()),a['out']-b['out'])
    for k in ab:
        np.testing.assert_allclose(ab[k],-ba[k])


def test_disk_face_side_and_corner():
    points = np.array([[.01,0,.021],[.08,0,0],[.079,0,-.010]])
    face = np.tile([0.,0.,1.],(3,1))
    p,n = repeat.disk(points,face)
    np.testing.assert_allclose(p,[[.01,0,.006],[.076,0,0],[.076,0,-.006]])
    np.testing.assert_allclose(n,[[0.,0.,1.],[1,0,0],[.6,0,-.8]])


def test_recount_and_fault_partition():
    a = impact.report()
    b = repeat.report()
    assert a['phase'] and not a['advance'] and b['advance']
    for p in a['panels']:
        for key in ('all','inside','same'):
            np.testing.assert_allclose(sum(p[key]['shares'].values()),1.)
    for p in b['panels']:
        g = p['repeat']
        for z in g['bins']+[g['all']]:
            assert z['n']==sum(z[k] for k in ('retained','missing','rim','other'))
