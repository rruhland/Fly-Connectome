import numpy as np
from scripts.continual import reuse_score as score


def test_only_chosen_awards_influence_memory():
    f = np.array([.3,1.2,.3,0.,-3.,.1])
    cues = np.tile(f,(5,1))
    practice = [f,f]
    legal = np.zeros((5,3),bool)
    a = score.play(cues,practice,legal,'online')
    assert a.tolist()[:3]==[1,2,0]
    flipped = np.ones_like(legal)
    flipped[np.arange(len(a)),a] = False
    np.testing.assert_array_equal(a,score.play(cues,practice,flipped,'online'))
    assert np.all(score.play(cues,practice,legal,'frozen')==1)


def test_reconstruct_unseen_movements_and_score():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    assert not r['retain'] and not r['passed']
    assert [len(p['moves']['adapted']['legal']['gains']) for p in r['panels']]==[6,0]
