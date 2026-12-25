from scripts.continual import release_stage as study


def test_every_release_and_hold():
    d = study.load(study.ROOT/'results.json',set())
    assert d['panels']=={k:study.summarize(v) for k,v in d['data'].items()}
    for k,v in d['panels'].items():
        assert v['priority']==['clearance'] and not v['held']
        assert v['n']+4==len(d['data'][k])
    assert sum(v['misses'] for v in d['panels'].values())==13


def test_one_persistently_missing_edge_on_clearance_misses():
    cases = []
    for panel in (study.first,study.fresh):
        for g in range(4):
            for r in study.sim.play.read(panel.path(g)):
                if r['role']!='nearest' or r['level'] is None:
                    continue
                result = study.evaluate(r)
                if result['stage']=='clearance':
                    masks = {tuple(v is None for v in d['gate']['shifts'])
                             for d in r['detections'] if d['gate']['evidence']}
                    assert masks in ({(False,True)},{(True,False)})
                    cases.append(r['seed'])
    assert len(cases)==12
