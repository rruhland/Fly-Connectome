import numpy as np

from scripts.experimental.tt605_report import effects


def test_delta_error_is_parent_balanced_and_requires_zero():
    rows = [dict(parent=p,j=j,width="compact" if p==1 else "lateral")
            for p,j in [(1,0),(1,1),(2,0),(2,1),(2,2),(3,1),(3,2)]]
    y = np.array([[0.,0.,0.],[0.,1.,.1],[0.,2.,0.],[0.,5.,0.],
                  [0.,5.,0.],[0.,0.,0.],[0.,100.,0.]])
    result = effects(rows,y,np.zeros_like(y))
    assert result["parents"]==2
    assert result["material"]==dict(compact=[0,1],lateral=[0,2])
    np.testing.assert_allclose(result["rmse"][1], np.sqrt(5))
    assert effects(rows,y,y+100)["combined"] < 1e-12
