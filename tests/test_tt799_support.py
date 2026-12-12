import numpy as np

from scripts.experimental import tt799_support as S


def test_influence_matches_renormalized_empirical_weight_change():
    rng = np.random.default_rng(799)
    x,y = rng.normal(size=(100,6)),rng.normal(size=(100,40))
    m = S.T.M.F.D.E.T.J.Prior(x,y)
    q = x[5]+.1
    beta,change,dist,l1 = S.influence(m,q)
    np.testing.assert_allclose(beta,m.predict(q),atol=1.e-12)
    np.testing.assert_allclose(change.sum(0),0,atol=1.e-12)
    d,i = m.tree.query(q,k=80)
    z = np.column_stack([np.ones(80),x[i]-q])
    def evaluate(eps):
        w = 1./np.maximum(d,.12)**2
        w[2] *= np.exp(eps)
        op = z.T*(w/w.sum())
        a = op@z+np.diag([0.]+[.025]*6)
        return np.linalg.solve(a,op@y[i])[0]
    np.testing.assert_allclose((evaluate(1.e-5)-evaluate(-1.e-5))/2.e-5,change[2],atol=1.e-8)
