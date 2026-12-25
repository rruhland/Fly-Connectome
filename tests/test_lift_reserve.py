from scripts.continual import lift_reserve_score as study


def test_comparison_and_matched_reversals():
    d = study.debt.load(study.ROOT/'results.json',set())
    assert study.decide(d)==d['checks']
    assert study.movement()==d['matched']
    assert len({v['seconds'] for v in d['matched'].values()})==1
    assert not d['advance']
