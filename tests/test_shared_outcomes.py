import numpy as np
from scripts.continual import shared_score as score
from scripts.continual.shared_outcomes import Player,kernel,NOISE


def test_sequential_predictions_equal_batch_solution():
    bank,panels,_ = score.load()
    x,y,_ = panels[0]
    actions = np.array([0,3,4,7,1,7])
    n = len(actions)
    model = Player(bank,'full')
    base = model.predict(x)
    for i,a in enumerate(actions):
        model.update(x[i],a,y[i,a,0],model.predict(x[i:i+1])[0,a])
    moment = bank[2]
    K = kernel(x[:n],x[:n])*moment[actions[:,None],actions]
    residual = y[np.arange(n),actions,0]-base[np.arange(n),actions]
    alpha = np.linalg.solve(K+NOISE*np.eye(n),residual)
    np.testing.assert_allclose(model.predict(x),base+(kernel(x,x[:n])*alpha)@moment[actions],atol=1e-12)


def test_only_revealed_awards_matter():
    bank,panels,_ = score.load()
    for x,y,launch in panels:
        a,p,*_ = score.play(bank,x,y,launch,'full')
        change = ~y
        change[np.arange(len(x)),a,0] = y[np.arange(len(x)),a,0]
        b,q,*_ = score.play(bank,x,change,launch,'full')
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(p,q)


def test_reproduce_order_and_scores():
    r = score.report()
    saved = score._read(score.ROOT/'results.json')
    for k in ('passed','order','shared','panels','pins'):
        assert r[k]==saved[k]
