import numpy as np
from scripts.experimental import tt741_code_fidelity as C


def test_decodes_same_movement_as_capacity_trial():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(20,5))
    v = C.decode(C.code(x))[0]
    b = np.zeros(100),np.eye(100)
    np.testing.assert_allclose(v,list(C.P.compress(x,b))[4],rtol=0,atol=1.e-14)
    np.testing.assert_allclose(C.code(v),C.code(x),atol=1.e-14)


def test_old_and_new_successes_cannot_replace_lost_coach_repairs():
    def row(old,teacher,legal):
        return dict(case=dict(paid=old),teacher=teacher,results=[dict(legal=v) for v in legal])
    rows = [row(False,True,[1,1,0,0])]*15 + [row(False,False,[1,1,1,1])]*3 + [row(True,True,[1,1,1,1])]*20
    result = C.stats(rows)
    assert result['legal'][0]==38 and not result['advance']
    assert C.stats(rows+[rows[0]])['advance']
