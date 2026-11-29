import numpy as np

from scripts.experimental.tt113_family_report import choose, records


def test_family_choice_requires_paid_current_and_next_before_ordinary_uplift():
    base=np.array([[1,1,0]]*6)
    unsafe=np.array([[1,0,1]]*6)
    high=np.array([[1,1,1]]*3+[[1,0,0]]*3)
    absent=records({"draws":[]})
    m=np.array([base,unsafe,high,absent])
    assert choose(m,slice(0,3))==2
    assert choose(m,slice(3,6))==0
    assert np.count_nonzero(absent)==0
