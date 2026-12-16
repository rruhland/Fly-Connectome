import numpy as np
from scripts.continual import packet_age as task


def test_arrival_and_point_boundary():
    m = task.Observer(3)
    x = np.arange(6.)
    for i in range(3):
        p = m.receive(x+i)
        np.testing.assert_array_equal(p[0],p[2])
        assert m.carry.n==0
    m.receive(x+3)
    assert m.carry.n==1
    m.reset()
    m.receive(x)
    m.receive(None)
    m.receive(x)
    m.receive(None)
    m.receive(x)
    assert m.carry.n==1


def test_target_cannot_train_own_prediction():
    for age in (1,3):
        z = np.random.default_rng(0).normal(size=(25,6))
        a,b = task.Observer(age),task.Observer(age)
        changed = z.copy()
        changed[10,:3] += .1
        rows1,_ = task.point(a,z,[])
        rows2,_ = task.point(b,changed,[10])
        for i in range(age,10):
            assert rows1[i]['error']==rows2[i]['error']
        for i in range(11,10+age):
            assert rows1[i]['error']==rows2[i]['error']
        assert rows1[10]['writes']==max(0,11-2*age)
        assert a.carry.n==b.carry.n==25-2*age


def test_reissued_delayed_streams():
    saved = task._read(task.ROOT/'results.json')
    assert all(task.digest(k)==v for k,v in saved['pins'].items())
    games = task._read(task.data.play.ROOT/'center'/'live-0.json.gz')['games']
    drops = []
    for slot in range(4):
        d = task._read(task.data.wrist.ROOT/f'case-{slot}.json.gz')
        drops.append(next(k for k in d['rows'] if k['role']=='online'))
    for age in (1,3):
        stats,rows = task.evaluate(age,games,drops)
        assert rows==task._read(task.ROOT/f'errors-{age}.json.gz')
        s = saved['scores'][str(age)]
        stats['policies'] = list(stats['policies'])
        del s['p99_us'],stats['p99_us']
        assert s==stats
