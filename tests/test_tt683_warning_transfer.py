import numpy as np
from scripts.experimental import tt683_warning_transfer as T


def test_compiled_risk_on_trees_of_different_depth():
    rng = np.random.default_rng(683)
    x = rng.normal(size=(80,6))
    y = (x[:,0]+.5*x[:,2]>0)
    estimator = T.fit_tree(x,y)
    tree = T.compile_trees(estimator)
    z = rng.normal(size=(12,6))
    np.testing.assert_allclose([T.predict(tree,v) for v in z],estimator.predict_proba(z)[:,1],atol=1.e-12,rtol=0)


def test_threshold_never_recomputed_on_held_panel():
    a = T.stats(np.array([.3,.4,.5,.6]),.7,np.array([True,False,True,True]))
    assert a["flagged"]==a["found"]==0
