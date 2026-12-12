import pytest
from scripts.experimental import tt667_preparation_authority as H


def test_alternative_requires_same_sight_and_preserves_earlier_history():
    a = [{"x":[i],"q":[1],"ref":[2]} for i in range(11)]
    b = [dict(v,q=[3]) for v in a]
    earlier = [None]*(H.T.D.T.WINDOW-10)
    row = dict(case={"arrival":"a"},history=earlier+a+[{"future":True}])
    z = dict(arrival="a",history=dict(stock=a,guide=b))
    assert H.substitute(row,z)["history"]==earlier+b
    b[5]["x"] = [999]
    with pytest.raises(AssertionError):
        H.substitute(row,z)
