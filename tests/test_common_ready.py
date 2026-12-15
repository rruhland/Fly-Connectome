from scripts.continual import common_ready_score as s


def test_margin_excludes_unstable_low_and_ordinary_gains():
    def row(low,was,now,stable):
        return dict(launch=1,index=[1,0,1],low=low,trials=dict(stock=dict(won=was),
                     ready=dict(won=now,stable=stable,hit=True)))
    v = s.summary([row(True,False,True,False),row(False,False,True,True),
                   row(False,True,False,False)],'ready')
    assert v['won']==2 and v['margin']==-1


def test_pinned_results():
    assert s.report()==s._read(s.ROOT/'results.json')
