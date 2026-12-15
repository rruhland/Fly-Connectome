import numpy as np
from scripts.continual import unseen_tool as t


def test_launch_quarters():
    ids = [1,1,1,2,2,3,4,5,6,7,8,8]
    assert t.schedule(ids).tolist()==[0,0,0,0,0,1,1,2,2,3,3,3]


def test_updates_equal_batch_ridge():
    history = np.array([[.1,0,1.],[.08,1,1.],[.13,2,0.]])
    model = t.train(history)
    z = np.stack([model.inputs(x)[int(k)] for x,k,_ in history])
    np.testing.assert_allclose(model.A,np.eye(6)+z.T@z)
    np.testing.assert_allclose(model.b,z.T@(history[:,2]-.5))


def test_only_chosen_award():
    ids = np.arange(20)
    prior = t.Values(.2)
    angles = np.linspace(.15,.23,20)
    wins = np.zeros((20,3),bool)
    old,m = t.play(prior,angles,wins,ids,'carry')
    wins[:] = True
    wins[ids,old] = False
    q,n = t.play(prior,angles,wins,ids,'carry')
    np.testing.assert_array_equal(q,old)
    np.testing.assert_allclose(m.A,n.A)
    np.testing.assert_allclose(m.b,n.b)
    np.testing.assert_allclose(prior.A,np.eye(6))
    wins[9:] = True
    angles[10:] = .31
    other,_ = t.play(prior,angles,wins,ids,'carry')
    np.testing.assert_array_equal(other[:10],old[:10])


def test_withholding_and_probe():
    x = np.zeros((203,3,2))
    y = np.zeros((203,3,3),bool)
    ids = np.arange(203)
    def play():
        return t.run(x,y,y,ids,slice(148,None),slice(0,61),0,1,2)
    a = play()
    x[61:148,1] = 100.
    y[61:148,1] = True
    assert play()==a
    y[:61] = True
    b = play()
    assert b['rows']==a['rows'] and a['retention']!=b['retention']


def test_replay():
    d = t.report()
    assert d==t._read(t.ROOT/'results.json')
    for lens in d['data'].values():
        for panel in lens.values():
            a = panel['all']
            r = a['retention']
            assert r['before']+r['gained']==r['lost']+r['after']
            for s in a['results'].values():
                assert s['stable']==s['new']+s['familiar']
                assert s['stable']==s['gained']+a['results']['frozen']['stable']-s['lost']
