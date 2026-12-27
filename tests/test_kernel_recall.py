import numpy as np
import pytest

from scripts.continual import kernel_recall as m


def test_current_preparation_retrieves_the_match_even_on_return():
    a = np.zeros(600)
    z = np.full((3,8),.1)
    b = [(np.zeros(3),z),(np.ones(3),-z)]
    out,w = m.recall(a,b)
    assert .92<w[0]<.93 and w[1]<1.e-9
    assert (out[:24]>0).all()
    np.testing.assert_array_equal(out[24:],a[24:])
    assert (m.recall(a,b,'recent')[0][:24]<0).all()
    assert (m.recall(a,b,'pooled')[0][:24]==0).all()


def test_unseen_and_missing_experience():
    a = np.zeros(600)
    np.testing.assert_array_equal(m.recall(a,[])[0],a)
    np.testing.assert_array_equal(m.recall(a,[(np.zeros(3),None)])[0],a)
    with pytest.raises(ValueError):
        m.recall(a,[],'unrecognized')
    with pytest.raises(ValueError):
        m.recall(a,[(np.zeros(3),None)],'swap',[])


def test_swap_is_by_slot_with_no_invented_lesson():
    a = np.zeros(600)
    b = [(np.zeros(3),np.ones((3,8)))]
    out,w = m.recall(a,b,'swap',[(np.zeros(3),None)])
    assert w[0]>0
    np.testing.assert_array_equal(out,a)


def test_prediction_passes_but_motion_loses():
    # Load the earlier study separately to limit nested pytest imports.
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import kernel_recall_film as f
    data = f.pair.read(f.ROOT/'results.json.gz')
    for panel,(_,width) in f.SIZE.items():
        group = data['panels'][panel]
        assert f.score.summarize(group['rows'],width)==group['stats']
        assert group['stats']['passed']
        results = f.summary(group['rows'],width)
        assert results['association']['loss']==2 and results['association']['gain']==0
