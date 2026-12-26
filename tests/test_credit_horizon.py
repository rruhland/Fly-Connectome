import json

from scripts.continual import credit_horizon as study, credit_horizon_score as score


def test_horizon_never_crosses_installations():
    assert [study.length(j) for j in range(6)] == [2,3,4,5,6,6]
    rows = json.loads((study.ROOT/'results.json').read_bytes())['rows']
    assert len(rows)==24
    for row in rows:
        past = row['now']
        future = row['following']
        assert (future is None)==(row['j']==5)
        if future:
            assert future['seed']==past['seed']+1
        assert row['choices']['always']==bool(row['proof'])
        if not row['proof']:
            assert past['altered'] is None and past['delta']==0
        else:
            assert not past['prep'] and not past['response']
            assert past['altered'] is not None


def test_eligibility_does_not_treat_missing_followup_as_a_tie():
    q = json.loads((study.ROOT/'results.json').read_bytes())
    for k,s in q['stats'].items():
        assert s==score.contrast(q['rows'],k)
        for at in ('now','following'):
            trials = [v[at] for v in q['rows'] if v['choices'][k] and v[at] is not None]
            assert s[at]['n']==len(trials)
            assert sum(t['one']['hits']-t['base']['hits'] for t in trials)==s[at]['delta']
    assert q['stats']['always']['now']['n']==19
    assert q['stats']['always']['following']['n']==17


def test_five_hits_under_a_single_change_then_loses_one():
    q = json.loads((study.ROOT/'results.json').read_bytes())
    t = next(r for r in q['rows'] if r['now']['seed']==157020)
    assert t['now']['one']['hits']==5 and t['now']['base']['hits']==3
    assert t['following']['delta']==-1
    assert t['following']['prep'] and t['following']['response']
