from scripts.continual import probe_again_score as study


def test_time_and_motion_budget():
    d = study.load(study.ROOT/'results.json',set())
    for k,b in d['budget'].items():
        assert b['seconds']==4*(1150+110+(1260 if k=='probe' else 0))/30
        assert b['pairs_per_min']==60*b['pairs']/b['seconds']
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds'],d['budget']).items())
    assert len(d["waits"]["probe"])==4 and len(d["groups"]["probe"])==40
