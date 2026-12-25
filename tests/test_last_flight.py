from scripts.continual import last_flight_score as study


def test_only_last_outcome_removed():
    edge = dict(wrist=1.,side=None)
    f = study.source.memory('filter')
    past = []
    for i,y in enumerate((1.,2.,10.)):
        cue = f.read([edge]*i,0.)
        past.append(dict(cue=cue,lesson=dict(adjusted=y),prefix=dict(origin=[0.])))
        f.update(cue,past[-1]['lesson'],[0.])
    assert study.run.read(past,dict(edges=[edge]*3),0.)['estimate']==4.
    assert f.read([edge]*3,0.)['estimate']>10.


def test_causal_regrade():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['records']).items())
    assert d['framing']==study.framing()
    assert d['framing']['filter']['low']>.75>d['framing']['relay']['high']
    assert len({r['keep']['seed'] for r in d['records']})==24
    for r in d['records']:
        if r['lesson'] is None:
            assert r['source']=='filter' and r['keep']==r['omit']
