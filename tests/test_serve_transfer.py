import numpy as np
from scripts.continual import serve_risk as model,serve_risk_score as stream
from scripts.continual import serve_transfer_score as matched,risk_repeat_score as repeat


def test_check_original_and_alternatives():
    result = matched.report()
    assert not result['early'] and result['opportunity']
    assert sum(p['stock']['legal'] for p in result['panels'])==28
    assert sum(len(p['early']['saved']) for p in result['panels'])==3
    assert sum(len(p['early']['lost']) for p in result['panels'])==11
    assert result['lead']==[7,9,12]


def test_one_neighbor_and_five_have_different_semantics():
    for mode in ('nearest','frozen'):
        player = model.Risk(mode)
        for i in range(5):
            player.add(np.full(11,i),i!=0)
        use,near,votes = player.decide(np.zeros(11))
        assert votes==1 and near[0]==0
        assert use==(mode=='nearest')


def test_no_counterfactual_or_same_launch_updates():
    practice,test,data = stream.load(set())
    for mode in ('cold','online'):
        observed = []
        def read(i,a):
            observed.append((i,a))
            y = data['outcome'][i,a]
            return bool(y[0]),bool(y.all())
        rows = stream.play(mode,practice,test,read)
        assert observed==[(i,r['action']) for i,r in enumerate(rows)]
        seen = set() if mode=='cold' else {r[0] for r in practice}
        for r in rows:
            assert len(seen)==r['n']
            assert set(r['neighbors'])<=seen
            assert r['launch'] not in seen
            if r['action']==0:
                seen.add(r['launch'])


def test_replication_matches_frozen_fit_and_stored_scores():
    result = repeat.report()
    assert result['scores']==repeat._read(repeat.ROOT/'results.json')['scores']
    practice,test,_ = stream.load(set())
    repertoire = {r[0] for r in practice}
    seen = set(repertoire)
    for row,ongoing in zip(result['records']['nearest'],result['records']['nearest_online'],strict=True):
        assert row['n']==80 and row['neighbors'][0] in repertoire
        assert ongoing['n']==len(seen) and ongoing['neighbors'][0] in seen
        if ongoing['action']==0:
            seen.add(ongoing['launch'])
    assert not set(v[0] for v in test)&set(v['launch'] for v in result['records']['nearest'])
