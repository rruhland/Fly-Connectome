from scripts.continual import opening_score as s


def test_extension_decision_and_complete_games():
    first = s._read(s.ROOT/'first.json')
    out = s._read(s.ROOT/'results.json')
    assert out==s.report()
    assert first['extend'] and first['comparisons']['switched_stock']==out['comparisons']['switched_stock']
    assert first['comparisons']['switched_stock']['openings']==[9,15]
    assert set(out['panels'])=={'stock','long','switched'}
    assert all(len(v['scores'])==16 for v in out['panels'].values())
    assert all(v['same_camera']==16 for v in out['comparisons'].values())


def test_openings_are_counted_separately():
    rows = [dict(won=outcome,optical=0.,command=.1) for outcome in
            ([True,False],[True,True],[False,True],[False,False])]
    d = s.summary(rows)
    assert d['openings']==[2,2] and d['gains']==[2] and d['losses']==[0]
