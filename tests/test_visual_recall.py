import numpy as np
from scripts.continual import visual_recall as v


def test_mask_rejection_and_weight():
    masks = np.zeros((4,288,384),bool)
    masks[0,130:150,180:200] = True
    masks[1,20:40,20:40] = True
    masks[2,0:20,20:40] = True
    masks[3,20:25,40:45] = True
    values = v.measure(np.packbits(masks,axis=-1))
    assert values[0,0]>values[1,0] and values[0,1]==values[1,1]
    assert np.isnan(values[2:]).all()


def test_prior_uses_one_action():
    x = np.arange(18).reshape(6,3)
    awards = np.ones((6,3,3))
    for i in range(6):
        awards[i,:,i%3] = 0
    bank = v.prior(x,awards)
    assert bank.shape==(18,3) and (bank[:,2]==0).all()
    assert (v.estimate(bank,np.nan)<.5).all()


def test_no_peeking_or_alternate_feedback():
    prior = np.array([[.2,0,1.],[.1,1,1.]])
    query = np.tile([.2,.1],10)
    awards = np.zeros((20,3))
    keys = list(range(20))
    a = v.play(prior,query,awards,keys,'carry')
    awards[:] = 1
    awards[np.arange(10),a[:10]] = 0
    query[11:] = 2.
    b = v.play(prior,query,awards,keys,'carry')
    np.testing.assert_array_equal(a[:11],b[:11])
    assert a[0]==0 and a[1]==1


def test_recall_archive():
    d = v.report()
    assert d==v._read(v.ROOT/'results.json')
    for conditions in d['totals'].values():
        for panel in conditions.values():
            for row in panel.values():
                assert row['stable']==row['early']+row['rest']
                assert row['stable']==panel['stay']['stable']+row['added']-row['lost']
