from scripts.continual import unfamiliar_settling_score as study


def test_ready_window_is_not_persistent_settling():
    d = study.load(study.ROOT/'results.json',set())
    assert len(d['rows'])==44
    assert study.prediction.grade(d['rows'])==d['metrics']
    for k in study.prediction.ROLES:
        assert study.second_rise(d['rows'],k)==d['rise'][k]
    assert len(d['rise']['accumulate'])==4
    assert not d['metrics']['accumulate']['flags']
    for panel in study.load(study.prediction.ROOT/'results.json',set())['parts'].values():
        assert study.second_rise(panel['rows'],'accumulate')==[]


def test_tool_assignments_restore():
    initial = study.run.blades.BLADES
    with study.run.study():
        assert study.run.blades.BLADES==study.run.BLADES
        for g in range(4):
            records = study.sim.play.read(study.run.path(g))
            assert [r['seed'] for r in records]==[x[0][0]['seed'] for x in study.run.offers(g)]
    assert study.run.blades.BLADES is initial
