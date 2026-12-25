from scripts.continual import lift_window as study


def test_same_point_profiles_and_displaced_wins():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    valid = [r for r in d['rows'] if r.get('active') and r['started']]
    assert len(valid)==74
    assert all(0<=v['support']<=2000/30+1e-8 for v in valid)
    assert all(v['peak']>=v['third']-.01 for v in valid)
    assert all(v['before']==0 for v in valid if not v['pair'])
    lost = {v['seed'] for v in valid if v['pair'] and v['before']<7}
    assert {102928,102930,102937}<=lost
