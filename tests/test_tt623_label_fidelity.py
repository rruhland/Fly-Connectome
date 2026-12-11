import numpy as np
from scripts.experimental import tt623_label_fidelity as T, tt623_report as R


def test_actual_provided_suffix_respects_reference_saturation_and_hold():
    a = np.ones(6)
    g = T.goals(.95*a,[.8*a,-.7*a],.2*a,-a,a)
    assert g.shape==(21,6)
    np.testing.assert_allclose(g[0],a)
    np.testing.assert_allclose(g[1:],.86)


def test_parent_comparison_scores_lower_loss_and_ties():
    p = {"demo-"+k:dict(loss=l) for k,l in zip("abc",[1.,1.,2.])}
    assert R.score(dict(a=True,b=False,c=False),p,"demo-")==.75
    assert R.score(dict(a=True,b=True,c=True),p,"demo-") is None
    assert R.classification([(1,1),(1,1),(0,1)])["balanced"]==.5
