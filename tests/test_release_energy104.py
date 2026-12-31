import numpy as np
import pytest

from scripts.continual import release_energy104 as app
from scripts.continual import release_energy104_teacher as scope
from scripts.continual import release_energy104_score as score


def test_higher_ball_leaves_lateral_and_body():
    a=np.random.default_rng(4210).normal(size=(4,192))
    a[:,120]=0.
    b=app.adjust(a,160)
    assert not np.shares_memory(a,b)
    np.testing.assert_allclose(b[:,117],a[:,117]+.16)
    np.testing.assert_array_equal(np.delete(a,117,axis=1),np.delete(b,117,axis=1))
    a[0,120]=1.
    with pytest.raises(ValueError):
        app.adjust(a,80)


def test_never_exclude_a_wait():
    r=dict(active=False,command=np.zeros((60,5)))
    j,k,u=scope.shift(r,.18,240)
    assert (j,k)==(60,0)
    assert not u.any()


def test_teacher_preserves_length_and_hold():
    a=np.zeros((60,5))
    a[5:,1:4]=2
    r=dict(active=True,command=a,start=5,end=40)
    j,k,u=scope.shift(r,.18,160)
    assert j>5 and k-j==35 and np.all(u[:j]==0)
    np.testing.assert_array_equal(u[j:k],a[5:40])
    assert np.all(u[k:,1:4]==2)


def test_paired_retention_with_opposite_changes():
    def rows(x):
        return [dict(i=0,j=j,combined=q) for j,q in enumerate(x)]
    d=score.contrast(rows([1,2,0,1]),rows([0,0,2,2]))
    assert d[0]==dict(gained=2,lost=1)
    assert d[1]==dict(gained=1,lost=2)
    assert d[2]==dict(gained=0,lost=0)
    with pytest.raises(AssertionError):
        score.contrast(rows([1]),rows([1,2]))
