import numpy as np
from scripts.continual import blade_router as r,blade_score


def examples():
    tick = dict(q=np.zeros(5),ref=np.zeros(5))
    u = np.zeros((32,5))
    limits = np.array([[.08]*5,[-1.7]*5,[1.7]*5])
    rows = []
    for n,z in enumerate([1.,1.5,1.]):
        d = dict(panel='cl087',key=np.ones(14),single=[0.,z,1.],base=[0.,z,1.],
                 seen=[0.,z,1.],n=n,paid=True)
        rows.append((d,tick,u,1.))
    return rows,limits


def test_no_credit_from_unplayed_ordinary_stroke():
    rows,limits = examples()
    a = r.play(rows,limits,'carry')
    assert [q['high'] for q in a]==[False,True,False]
    rows[1][0]['seen'][1] = -5.
    rows[1] = (*rows[1][:3],3.)
    assert r.play(rows,limits,'carry')==a
    rows[0][0]['seen'][1] += .1
    b = r.play(rows,limits,'carry')
    assert b[0]==a[0] and a[1]!=b[1]


def test_history_and_feedback():
    old = r._read(r.g.ROOT/'results.json')['rows'][41:]
    d = r._read(r.DATA)['decisions']
    for name,rows in d.items():
        n = 0 if name=='cold' else 41
        for query,actual in zip(rows,old,strict=True):
            assert query['trained']==n
            if name!='frozen' and not query['high']:
                n += int(name not in ('wins','faults') or (name=='wins')==actual['paid'])


def test_native_replication():
    d = r._read(r.ROOT/'results.json')
    assert blade_score.score()==d
    v = d['scores']
    assert v['original']['all']['legal']['n']==18
    assert v['original']['all']['nine']['n']==12
    assert v['fixed']['all']['used']==18
    assert v['fixed']['all']['legal']['n']==18
    assert v['fixed']['all']['nine']['n']==12
