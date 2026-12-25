from scripts.continual import variable_setup_score as study


def test_fresh_streams_include_changes_and_misses():
    d = study.load(study.ROOT/'results.json',set())
    expected = study.base.contrast(d['groups'],d['waits'],d['holds'],study.ROLES)
    assert all(d[k]==v for k,v in expected.items())
    assert d['diagnostic']==study.control.summary(sum(d['data'],[]))
    for k,v in d['groups'].items():
        assert len(v)==48 and len(d['waits'][k])==4
        assert sum(r['moved'] for r in v)==17
        assert sum(d['admitted'][k].values())==48
        for r in v:
            src = r['cue']['source']
            if src is not None:
                assert src<r['offer'] and v[12*r['group']+src]['feedback']
    assert all(d['first'])
    assert d['parts']['later']['changes']['shadow']['pair']['losses']==[]


def test_external_view_changes_independently():
    events = set()
    for g in range(4):
        seq = list(study.run.offers(g))
        for j in range(1,12):
            moved = seq[j][1]!=seq[j-1][1]
            assert moved==(study.SIDE[g][j]!=study.SIDE[g][j-1])
            events.add((study.base.event(study.SCHEDULE[g],j),moved))
    assert len(events)==6
