import copy
import numpy as np
from scripts.continual import blade_credit as c


def test_chosen_feedback_only():
    practice,stream,_ = c.dataset(set())
    pred = c.play(practice,stream,'online')
    alt = copy.deepcopy(stream)
    for sample in alt:
        k = int(pred[sample['n'],2])
        sample['score'][1-k] = ~sample['score'][1-k]
        if k:
            sample['z'] += 1.
    np.testing.assert_array_equal(pred[:,:5],c.play(practice,alt,'online')[:,:5])
    assert practice.count==41


def test_record_and_omission():
    d = c._read(c.ROOT/'results.json')
    assert all(c.digest(k)==v for k,v in d['pins'].items())
    assert d['sensitivity']==c.sensitivity(set())
    assert d['recorded']['frozen']['different']==[10]
    assert d['recorded']['cold']['gained']==[[],[]]
    np.testing.assert_allclose(d['means'],np.mean(d['shuffled'],axis=0))
    assert all(v==[20,14] for v in d['sensitivity']['totals'].values())


def test_shuffles_preserve_within_start_order():
    _,stream,_ = c.dataset(set())
    rng = np.random.default_rng(9715)
    for _ in range(4):
        order = list(c.order(stream,rng))
        assert sorted(z['n'] for z in order)==list(range(42))
        assert all((i<23)==(v['n']<23) for i,v in enumerate(order))
        for k in {t['block'] for t in stream}:
            assert [z['n'] for z in order if z['block']==k]==[z['n'] for z in stream if z['block']==k]
