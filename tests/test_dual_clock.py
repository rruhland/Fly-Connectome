from scripts.continual import dual_clock_score as study


def test_independent_clocks_and_all_held_controls():
    d = study.load(study.ROOT/'results.json',set())
    assert d['timing']
    for g,c in enumerate(d['clocks']):
        assert c==study.audit(g,study.sim.play.read(study.run.path(g)))
    result = study.grade(d['groups'],d['waits'],d['clocks'],d['windows'])
    assert all(v==d[k] for k,v in result.items())
    for k in study.ROLES:
        assert len(d['groups'][k])==24 and len(d['waits'][k])==4
